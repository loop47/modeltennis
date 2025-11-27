import os
import cv2
import requests
import numpy as np
import subprocess
import tempfile
import time

from tqdm import tqdm


def get_video_resolution(video_path):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        video_path
    ]
    output = subprocess.check_output(cmd).decode().strip()
    width, height = map(int, output.split('x'))
    return (width, height)


def decode_h265_to_images(h265_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(h265_bytes)
        temp_path = tmp_file.name
    cmd = [
        "ffmpeg",
        "-i", temp_path,
        "-f", "image2pipe",
        "-pix_fmt", "bgr24",
        "-vcodec", "rawvideo", "-"
    ]
    width, height = get_video_resolution(temp_path)
    print(width, height)
    pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    try:
        while True:
            raw_data = pipe.stdout.read(width * height * 3)
            if not raw_data:
                break
            frame = np.frombuffer(raw_data, dtype='uint8').reshape((height, width, 3))
            yield frame
    finally:
        try:
            os.remove(temp_path)
        except PermissionError:
            pass


def encode_frame_to_h265(frame: np.ndarray) -> bytes:
    """将OpenCV帧编码为裸H.265 NAL单元流"""
    height, width = frame.shape[:2]
    H265_BITRATE =10000

    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-i", "pipe:0",
        "-c:v", "libx265",
        "-x265-params",
        f"log-level=error:bitrate={H265_BITRATE}",
        "-g", "1",  # 每帧都是关键帧
        "-tune", "zerolatency",  # 零延迟模式
        "-f", "hevc",  # 输出HEVC格式
        "-bsf:v", "hevc_mp4toannexb",  # 转换为裸流
        "pipe:1"
    ]

    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    # 写入帧数据并获取输出
    out, err = process.communicate(frame.tobytes())
    if process.returncode != 0:
        raise RuntimeError(f"FFmpeg编码失败: {err.decode()}")

    return out  # 裸H.265 NAL单元流


class TennisVideoAnalyzer:
    def __init__(self, api_url="http://172.17.0.3:8000"):
        self.api_url = api_url

    def start_task(self, fps=30):
        task_id = None
        data = {"fps": fps}  # 使用传递的 fps 参数
        try:
            response = requests.post(self.api_url + '/start', json=data, timeout=10)  # 增加 timeout 参数
            if response.status_code == 200:
                print("Task started successfully:", response.json())
                task_id = response.json().get('task_id')
            else:
                print("Error:", response.status_code, response.text)
        except requests.exceptions.Timeout:
            print("连接超时，请检查网络或服务器状态")
        except requests.exceptions.RequestException as e:
            print("请求出错:", e)

        return task_id

    def submit_chunk(self, chunk_data, task_id):
        """提交视频片段"""
        if not task_id:
            raise ValueError("请先启动任务")
            

        # 拼接URL，确保task_id是路径的一部分
        url = f"http://172.17.0.3:8000/submit/{task_id}"
        print('发送数据')
        
        # 使用POST请求提交视频片段数据
        response = requests.post(url, data=chunk_data)
        print(response.json())
        
        # 检查响应状态，如果有错误则抛出异常
        response.raise_for_status()
        print(response.json())
        
        # 返回API响应的JSON数据
        return response.json()

    def end_task(self, task_id):
        """结束任务并获取结果"""
        if not task_id:
            raise ValueError("请先启动任务")

        response = requests.post(
            f"{self.api_url}/end/{task_id}"
        )
        response.raise_for_status()
        print(response.json())
        return response.json()

    def get_status(self):
        """获取任务状态"""
        if not self.task_id:
            raise ValueError("请先启动任务")

        response = requests.get(
            f"{self.api_url}/status/{self.task_id}"
        )
        response.raise_for_status()
        print(response.json())
        return response.json()

    def process_video(self):
        # 初始化任务
        print("初始化任务...")
        # response = requests.post(f"{API_BASE}/start")
        data = {"fps": 30}  # 使用传递的 fps 参数
        response = requests.post(self.api_url + '/start', json=data)
        if response.status_code == 200:
            task_id = response.json().get("task_id")
            print(f"获取到 task_id: {task_id}")
        else:
            print(f"创建任务失败，状态码: {response.status_code}, 响应: {response.text}")
            task_id = None
            print("task_id: ", task_id)
        if task_id:
            # 2. 读取视频并每90帧处理一次
            cap = cv2.VideoCapture('test.mp4')
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # 用来存储每次提交的90张图片
            frames_batch = []

            for i in tqdm(range(total_frames), desc="提交帧"):
                ret, frame = cap.read()
                if not ret:
                    break

                s_t = time.perf_counter()

                # 编码为H.265
                h265_data = encode_frame_to_h265(frame)

                # 将当前帧的H.265数据添加到batch
                frames_batch.append(h265_data)

                e_t = time.perf_counter()
                print(f"encode_frame_to_h265时间 cost: {e_t - s_t} 秒")

                # 如果已经收集了90张图片，则提交这批数据
                if len(frames_batch) == 90:
                    # 将90张帧一起提交
                    url = f"http://172.17.0.3:8000/submit/{task_id}"
                    response = requests.post(
                        url,
                        data=b"".join(frames_batch),  # 将所有90帧的H.265数据合并为一个字节串
                        headers={"Content-Type": "application/octet-stream"}
                    )
                    if response.status_code == 200:
                        print(f"成功提交了 90 张帧，task_id: {task_id}")
                    else:
                        print(f"提交失败，状态码: {response.status_code}, 响应: {response.text}")

                    # 清空 frames_batch 以收集下一批90张帧
                    frames_batch = []

            # 如果视频结束后还有不足90张的帧，提交剩余的帧
            if frames_batch:
                url = f"http://172.17.0.3:8000/submit/{task_id}"
                response = requests.post(
                    url,
                    data=b"".join(frames_batch),
                    headers={"Content-Type": "application/octet-stream"}
                )
                if response.status_code == 200:
                    print(f"成功提交剩余帧，task_id: {task_id}")
                else:
                    print(f"提交失败，状态码: {response.status_code}, 响应: {response.text}")
            cap.release()
            # 3. 获取结果
            print("获取检测结果...")
            url = f"http://172.17.0.3:8000/end/{task_id}"
            response = requests.post(url)
            # print(response.json())


if __name__ == "__main__":
    # 使用示例
    analyzer = TennisVideoAnalyzer()
    analyzer.process_video()
    # task_id = analyzer.start_task(30)
    # task_id = analyzer.end_task('f7465e09-9423-446b-a54d-d243f3ae54f8')
