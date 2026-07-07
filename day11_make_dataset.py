"""
Day 11: 构造评估数据集（10 条精简版）
"""
import os
from datasets import Dataset

# ============== 手动构造测试集 ==============
test_data = [
    {
        "question": "VM33 的视频分辨率是多少？",
        "ground_truth": "VM33 视频流式传输（stream）分辨率为 1080P @ 30FPS，本地录制（record）分辨率为 1440P @ 30FPS。",
    },
    {
        "question": "A21S 的 AI 降噪能消除多少种噪声？",
        "ground_truth": "A21S 配备 AI 2.0 深度学习算法，可消除 300+ 种环境噪声、回声和混响。",
    },
    {
        "question": "C50 是什么类型的产品？",
        "ground_truth": "C50 是一款 360° AI 智能会议摄像头，配备 12MP Sony CMOS 传感器，支持 AI 自动构图、Speaker Tracking、3 种工作模式。",
    },
    {
        "question": "10 人会议室推荐什么方案？",
        "ground_truth": "10 人属于 Small and Medium-Sized Conference Room（8-16 人），推荐 All-In-One 方案如 C45 SpeakerMic Cam，搭配 NearHub S Series IWB。",
    },
    {
        "question": "Pod cast 单人场景用什么设备？",
        "ground_truth": "单人 podcast 推荐 VM20 或 VM20 Pro 摄像头 1 台 + AM25X 桌面麦克风 1 支。",
    },
    {
        "question": "VM33 和 VM46 有什么区别？",
        "ground_truth": "VM33 是 5MP / 1440P 录制，10 倍光学变焦，定位入门直播；VM46 是 8MP，更高规格，定位专业直播。",
    },
    {
        "question": "A21S 最多支持多少台级联？",
        "ground_truth": "A21S 最多支持 8 台级联扩展，可适配不同大小的会议室，需 PoE 注入器辅助。",
    },
    {
        "question": "BYOM 是什么意思？",
        "ground_truth": "BYOM = Bring Your Own Meeting，意思是用户自带会议设备（用自己电脑的会议软件）接入会议室的音视频外设。",
    },
    {
        "question": "C45 适用多大的会议室？",
        "ground_truth": "C45 All-In-One Conference SpeakerMic Cam 适用 Small Meeting Rooms（约 6-10 人）。",
    },
    {
        "question": "Speaker Tracking 是什么功能？",
        "ground_truth": "Speaker Tracking 是 AI 自动追踪当前发言者，镜头自动切换到发言者画面。",
    },
]

# 转成 HuggingFace datasets 格式
dataset = Dataset.from_list(test_data)

# 保存
os.makedirs(r"D:\RAGfile\rag_learning\eval", exist_ok=True)
dataset.save_to_disk(r"D:\RAGfile\rag_learning\eval\test_dataset")
print(f"✓ 测试集已保存: {len(test_data)} 条")
print(f"  位置: D:\\RAGfile\\rag_learning\\eval\\test_dataset")
print(f"\n前 3 条预览：")
for i in range(3):
    print(f"\n[{i+1}] Q: {test_data[i]['question']}")
    print(f"    A: {test_data[i]['ground_truth'][:80]}...")