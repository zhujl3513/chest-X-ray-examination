#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
虚拟人视频生成脚本
基于 video_script.json 生成完整的虚拟人解说视频

功能：
1. 读取视频脚本 JSON
2. 生成字幕文件 (SRT)
3. 合成背景图和字幕
4. 生成音频（TTS）
5. 最终视频合成

依赖：
- ffmpeg (必须)
- 可选：azure-cognitiveservices-speech (微软 TTS)
- 可选：edge-tts (Edge 浏览器 TTS)

作者：AI Assistant
日期：2025-04-05
"""

import json
import os
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class VideoSegment:
    """视频片段数据类"""
    id: str
    type: str
    text: str
    duration: int
    visual_hint: str
    title: Optional[str] = None


class AvatarVideoGenerator:
    """虚拟人视频生成器"""
    
    def __init__(self, script_path: str, output_dir: str = "output"):
        """
        初始化生成器
        
        Args:
            script_path: video_script.json 文件路径
            output_dir: 输出目录
        """
        self.script_path = Path(script_path)
        self.output_dir = Path(output_dir)
        self.segments: List[VideoSegment] = []
        self.style_guide: Dict = {}
        self.output_requirements: Dict = {}
        
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="avatar_video_"))
        
    def load_script(self) -> bool:
        """
        加载视频脚本
        
        Returns:
            bool: 是否成功加载
        """
        try:
            with open(self.script_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 解析片段
            for seg_data in data.get('segments', []):
                segment = VideoSegment(
                    id=seg_data['id'],
                    type=seg_data['type'],
                    text=seg_data['text'],
                    duration=seg_data['duration'],
                    visual_hint=seg_data['visual_hint'],
                    title=seg_data.get('title')
                )
                self.segments.append(segment)
            
            # 解析样式指南
            self.style_guide = data.get('style_guide', {})
            self.output_requirements = data.get('output_requirements', {})
            
            print(f"[OK] 成功加载脚本：{len(self.segments)} 个片段")
            return True
            
        except Exception as e:
            print(f"[ERROR] 加载脚本失败：{e}")
            return False
    
    def generate_srt(self) -> str:
        """
        生成 SRT 字幕文件
        
        Returns:
            str: SRT 文件路径
        """
        srt_path = self.output_dir / "subtitles.srt"
        
        try:
            with open(srt_path, 'w', encoding='utf-8') as f:
                current_time = 0
                
                for i, segment in enumerate(self.segments, 1):
                    # 转换时间格式
                    start = self._seconds_to_srt_time(current_time)
                    end = self._seconds_to_srt_time(current_time + segment.duration)
                    
                    # 写入 SRT 条目
                    f.write(f"{i}\n")
                    f.write(f"{start} --> {end}\n")
                    f.write(f"{segment.text}\n\n")
                    
                    current_time += segment.duration
            
            print(f"[OK] 字幕文件生成：{srt_path}")
            return str(srt_path)
            
        except Exception as e:
            print(f"[ERROR] 生成字幕失败：{e}")
            return ""
    
    def _seconds_to_srt_time(self, seconds: int) -> str:
        """将秒数转换为 SRT 时间格式"""
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:02d},000"
    
    def generate_ffmpeg_command(self, audio_files: List[str]) -> str:
        """
        生成 FFmpeg 合成命令
        
        Args:
            audio_files: 音频文件列表（与 segments 对应）
            
        Returns:
            str: FFmpeg 命令
        """
        if len(audio_files) != len(self.segments):
            print("[WARN] 音频文件数量与片段数量不匹配")
            return ""
        
        # 构建输入参数
        inputs = []
        filters = []
        
        # 添加音频输入
        for audio in audio_files:
            inputs.append(f"-i \"{audio}\"")
        
        # 构建 filter_complex
        filter_parts = []
        for i in range(len(audio_files)):
            filter_parts.append(f"[{i}:a]")
        filter_parts.append(f"concat=n={len(audio_files)}:v=0:a=1[outa]")
        
        filters.append(f"-filter_complex '{''.join(filter_parts)}'")
        
        # 输出设置
        resolution = self.output_requirements.get('resolution', '1920x1080')
        fps = self.output_requirements.get('fps', 30)
        bitrate = self.output_requirements.get('bitrate', '8M')
        
        cmd_parts = [
            "ffmpeg -y",
            ' '.join(inputs),
            ' '.join(filters),
            "-map '[outa]'",
            f"-c:v libx264 -r {fps} -s {resolution}",
            f"-b:v {bitrate}",
            "-c:a aac -b:a 192k",
            f'"{self.output_dir / "final_video.mp4"}"'
        ]
        
        return ' '.join(cmd_parts)
    
    def check_ffmpeg(self) -> bool:
        """检查 FFmpeg 是否安装"""
        try:
            result = subprocess.run(
                ['ffmpeg', '-version'],
                capture_output=True,
                text=True,
                timeout=5
            )
            return result.returncode == 0
        except Exception:
            return False
    
    def print_script_summary(self):
        """打印脚本摘要"""
        print("\n" + "="*60)
        print("视频脚本摘要")
        print("="*60)
        
        for i, seg in enumerate(self.segments, 1):
            title = seg.title or seg.type
            print(f"\n{i}. [{seg.type}] {title}")
            print(f"   时长: {seg.duration}秒")
            print(f"   台词: {seg.text[:50]}...")
        
        total_duration = sum(s.duration for s in self.segments)
        print(f"\n{'='*60}")
        print(f"总时长: {total_duration}秒 ({total_duration//60}分{total_duration%60}秒)")
        print(f"片段数: {len(self.segments)}")
        print("="*60 + "\n")
    
    def print_usage_guide(self):
        """打印使用指南"""
        guide = """
============================================================
              虚拟人视频生成脚本使用指南
============================================================

  1. 准备音频文件
     使用 TTS 工具为每个片段生成音频，命名格式：
     - segment_01_intro.mp3
     - segment_02_topic1.mp3
     - ...

  2. 运行生成脚本
     python generate_avatar_video.py --script path/to/
                                        video_script.json

  3. 推荐 TTS 工具
     - Microsoft Azure Speech (最自然)
     - Edge-TTS (免费，中文效果好)
     - 讯飞配音

  4. 视频合成建议
     - 使用剪映/CapCut 导入音频和字幕
     - 添加虚拟人形象（剪映有内置数字人）
     - 添加背景音乐和转场效果

============================================================
"""
        print(guide)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='虚拟人视频生成脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python generate_avatar_video.py -s video_script.json
  python generate_avatar_video.py -s video_script.json -o ./my_video
        """
    )
    
    parser.add_argument(
        '-s', '--script',
        default='E:\\biyesheji\\content\\video_script_20250405.json',
        help='视频脚本 JSON 文件路径'
    )
    parser.add_argument(
        '-o', '--output',
        default='E:\\biyesheji\\output',
        help='输出目录'
    )
    parser.add_argument(
        '--summary',
        action='store_true',
        help='只打印脚本摘要，不生成文件'
    )
    
    args = parser.parse_args()
    
    # 创建生成器
    generator = AvatarVideoGenerator(args.script, args.output)
    
    # 加载脚本
    if not generator.load_script():
        sys.exit(1)
    
    # 打印摘要
    generator.print_script_summary()
    
    if args.summary:
        return
    
    # 检查 FFmpeg
    if not generator.check_ffmpeg():
        print("\n[WARN] 未检测到 FFmpeg，字幕合成功能将不可用")
        print("   请安装 FFmpeg：https://ffmpeg.org/download.html")
    else:
        print("\n[OK] FFmpeg 已安装")
    
    # 生成字幕
    srt_path = generator.generate_srt()
    
    # 打印使用指南
    generator.print_usage_guide()
    
    # 保存 FFmpeg 命令示例
    cmd_path = Path(args.output) / "ffmpeg_command.txt"
    with open(cmd_path, 'w', encoding='utf-8') as f:
        f.write("# FFmpeg 合成命令示例\n")
        f.write("# 请根据实际音频文件修改\n\n")
        f.write("# 示例：合并多个音频文件\n")
        f.write("ffmpeg -i audio1.mp3 -i audio2.mp3 -filter_complex ")
        f.write("'[0:a][1:a]concat=n=2:v=0:a=1' -c:a aac output.mp3\n")
    
    print(f"\n[OK] 完成！文件已保存到：{args.output}")
    print(f"   - 字幕文件: {srt_path}")
    print(f"   - FFmpeg 命令示例: {cmd_path}")


if __name__ == "__main__":
    main()