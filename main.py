import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from collections import deque, Counter
import time


# 定义与训练代码相同的模型结构
class ImprovedPoseClassificationMLP(nn.Module):
    def __init__(self, input_size=51, hidden_sizes=[128, 256, 128], num_classes=5, dropout_rate=0.3):
        super(ImprovedPoseClassificationMLP, self).__init__()
        
        self.layers = nn.ModuleList()
        
        # 输入层 -> 第一个隐藏层
        self.layers.append(nn.Linear(input_size, hidden_sizes[0]))
        
        # 添加隐藏层
        for i in range(len(hidden_sizes)-1):
            self.layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i+1]))
        
        # 最后一个隐藏层 -> 输出层
        self.layers.append(nn.Linear(hidden_sizes[-1], num_classes))
        
        # 批归一化层
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_sizes[i]) for i in range(len(hidden_sizes))
        ])
        
        # Dropout层，防止过拟合
        self.dropout = nn.Dropout(dropout_rate)
        
        # 激活函数
        self.activation = nn.LeakyReLU(0.1)
    
    def forward(self, x):
        # 应用网络层
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            # 应用批归一化（除了最后一层）
            x = self.batch_norms[i](x)
            # 应用激活函数
            x = self.activation(x)
            # 应用Dropout（除了最后一层）
            x = self.dropout(x)
        
        # 输出层，不应用激活函数和归一化
        x = self.layers[-1](x)
        return x

class FiveAnimalsExercise:
    def __init__(self):
        # 加载YOLOv8姿态估计模型
        print("加载姿态估计模型...")
        self.pose_model = YOLO('yolov8n-pose.pt')
        
        # 加载自定义训练的姿态分类器
        print("加载五禽戏分类器...")
        self.pose_classifier = ImprovedPoseClassificationMLP()
        self.pose_classifier.load_state_dict(torch.load('improved_pose_classifier.pt'))
        self.pose_classifier.eval()
        
        # 类别映射（英文界面显示）
        self.class_to_animal = {
            0: 'Tiger',
            1: 'Deer',
            2: 'Bear', 
            3: 'Monkey',
            4: 'Bird'
        }
        
        # 动效GIF文件路径
        self.gif_paths = {
            0: 'D:/AI-4-Media-Project-Xuyang-Zhang/tiger_animation.gif',
            1: 'D:/AI-4-Media-Project-Xuyang-Zhang/deer_animation.gif',
            2: 'D:/AI-4-Media-Project-Xuyang-Zhang/bear_animation.gif',
            3: 'D:/AI-4-Media-Project-Xuyang-Zhang/monkey_animation.gif',
            4: 'D:/AI-4-Media-Project-Xuyang-Zhang/crane_animation.gif'
        }
        
        # 预加载所有动效GIF
        print("加载动物动效...")
        self.animations = {}
        for class_idx, path in self.gif_paths.items():
            if os.path.exists(path):
                self.animations[class_idx] = self._load_gif(path)
                print(f"✓ 已加载: {self.class_to_animal[class_idx]}式动效")
            else:
                print(f"✗ 未找到: {self.class_to_animal[class_idx]}式动效文件 {path}")
                # 创建一个占位帧
                placeholder = np.ones((200, 200, 3), dtype=np.uint8) * 255
                cv2.putText(placeholder, f"Missing {self.class_to_animal[class_idx]}", 
                            (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.animations[class_idx] = [placeholder]
            
        # 姿态序列缓冲区
        self.pose_buffer = deque(maxlen=20)  # 存储姿态
        self.class_buffer = deque(maxlen=30)  # 存储分类结果
        
        # 当前匹配的动物
        self.current_match = None
        self.match_start_time = 0
        self.display_duration = 4  # 动效显示3秒
        
        # 多帧投票的阈值 - 提高要求
        self.vote_threshold = 0.85  # 需要超过85%的帧一致才算匹配
        self.confidence_threshold = 0.7  # 提高单帧置信度阈值
        self.min_frames_required = 20  # 至少需要累积20帧才开始识别
        
        # 动态置信度跟踪
        self.confidence_history = {}
        self.stability_duration = 5.0  # 需要2秒稳定姿势
        self.last_majority_class = None
        self.last_majority_time = 0
        
        # 程序状态
        self.is_detecting = False  # 是否正在检测
        self.startup_delay = True  # 启动后的延迟状态
        self.startup_delay_frames = 10  # 延迟的帧数
        self.frame_counter = 0  # 帧计数器
        
    def _load_gif(self, path):
        """加载GIF为帧序列，处理透明背景"""
        frames = []
        cap = cv2.VideoCapture(path)
        
        if not cap.isOpened():
            print(f"无法打开GIF文件: {path}")
            return [np.ones((200, 200, 3), dtype=np.uint8) * 255]
            
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            
        cap.release()
        
        if len(frames) == 0:
            print(f"GIF文件为空: {path}")
            return [np.ones((200, 200, 3), dtype=np.uint8) * 255]
            
        return frames
    
    def _check_keypoints_valid(self, keypoints):
        """检查关键点是否有效"""
        # 确保关键点不是空的
        if keypoints is None or len(keypoints) == 0:
            return False
            
        # 检查关键点维度
        if len(keypoints.flatten()) != 51:
            return False
            
        # 检查是否有NaN值
        if np.isnan(keypoints).any():
            return False
            
        # 确保关键点不全是0
        if np.all(keypoints == 0):
            return False
            
        return True
    
    def _classify_pose(self, pose_tensor):
        """对单帧姿态进行分类"""
        # 检查输入张量是否为空
        if pose_tensor is None or pose_tensor.shape[1] == 0:
            return None, 0.0
            
        # 确保张量形状正确
        if pose_tensor.shape[1] != 51:
            print(f"警告: 关键点维度不匹配: {pose_tensor.shape}")
            return None, 0.0
            
        try:
            with torch.no_grad():
                outputs = self.pose_classifier(pose_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)
            
            return predicted_class.item(), confidence.item()
        except Exception as e:
            print(f"分类错误: {e}")
            return None, 0.0
    
    def _get_majority_class(self):
        """使用多数投票确定最终分类结果"""
        if len(self.class_buffer) < self.min_frames_required:  # 确保有足够的样本
            return None, 0.0
        
        # 过滤None值
        valid_classes = [c for c in self.class_buffer if c is not None]
        
        if len(valid_classes) < self.min_frames_required:
            return None, 0.0
        
        # 统计各类别的票数
        vote_counter = Counter(valid_classes)
        
        # 找出票数最多的类别
        most_common = vote_counter.most_common(1)
        if not most_common:
            return None, 0.0
            
        majority_class, count = most_common[0]
        vote_ratio = count / len(valid_classes)
        
        # 添加到置信度历史记录用于稳定性检查
        current_time = time.time()
        
        # 更新观察到这个类别的时间
        self.confidence_history[majority_class] = current_time
        
        # 只有当票数超过阈值才返回结果
        if vote_ratio >= self.vote_threshold:
            # 检查这个类别是否足够稳定
            is_stable = False
            
            # 与前一个多数类相同且在稳定窗口内
            if (majority_class == self.last_majority_class and 
                current_time - self.last_majority_time < self.stability_duration):
                is_stable = True
                
            # 更新上一次多数类信息
            self.last_majority_class = majority_class
            self.last_majority_time = current_time
            
            if is_stable:
                return majority_class, vote_ratio
            else:
                return None, vote_ratio
        else:
            return None, vote_ratio
    
    def _overlay_transparent(self, background, overlay, x, y):
        """更好的透明叠加方法"""
        try:
            # 创建遮罩
            gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            
            # 确保背景区域大小正确
            h, w = overlay.shape[:2]
            if y+h > background.shape[0] or x+w > background.shape[1]:
                return background
                
            # 创建叠加区域的ROI
            roi = background[y:y+h, x:x+w]
            
            # 创建蒙版的彩色版本和反转版本
            mask_inv = cv2.bitwise_not(mask)
            
            # 取背景中不跟动效重合的部分
            bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
            
            # 取动效中需要显示的部分
            fg = cv2.bitwise_and(overlay, overlay, mask=mask)
            
            # 组合背景和前景
            dst = cv2.add(bg, fg)
            background[y:y+h, x:x+w] = dst
            
            return background
        except Exception as e:
            print(f"叠加错误: {e}")
            return background
    
    def process_frame(self, frame):
        """处理单帧并返回结果"""
        # 创建原始帧的副本
        output_frame = frame.copy()
        
        # 启动延迟 - 跳过最初几帧，等待摄像头稳定
        if self.startup_delay:
            self.frame_counter += 1
            if self.frame_counter > self.startup_delay_frames:
                self.startup_delay = False
                
            height, width = output_frame.shape[:2]
            
            # 添加半透明黑色背景
            overlay = output_frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
            output_frame = cv2.addWeighted(overlay, 0.5, output_frame, 0.5, 0)
            
            # 显示提示信息
            cv2.putText(output_frame, "Camera Warming Up...", (width//2 - 150, height//2 - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(output_frame, f"{int((self.frame_counter/self.startup_delay_frames)*100)}%", 
                       (width//2 - 30, height//2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            return output_frame
        
        # 如果不在检测状态，显示开始提示
        if not self.is_detecting:
            height, width = output_frame.shape[:2]
            
            # 添加半透明黑色背景
            overlay = output_frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
            output_frame = cv2.addWeighted(overlay, 0.5, output_frame, 0.5, 0)
            
            # 显示提示信息
            cv2.putText(output_frame, "Five Animals Qigong Recognition", (width//2 - 220, height//2 - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(output_frame, "Press 'S' to Start Detection", (width//2 - 180, height//2 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(output_frame, "Press 'ESC' to Exit", (width//2 - 120, height//2 + 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            return output_frame
        
        try:
            # 如果在检测状态，进行姿态识别
            # 运行YOLOv8检测人体姿态
            results = self.pose_model(frame, conf=0.3, verbose=False)  # 降低置信度避免过多问号，关闭详细输出
            
            # 绘制姿态关键点
            output_frame = results[0].plot()
            
            # 获取关键点
            if hasattr(results[0], 'keypoints') and results[0].keypoints.data.shape[0] > 0:
                try:
                    # 只取第一个人的关键点(假设画面中只有一个人)
                    keypoints = results[0].keypoints.data[0].cpu().numpy()
                    
                    # 检查关键点是否有效
                    if self._check_keypoints_valid(keypoints):
                        # 将关键点平铺为一维向量(与训练时保持一致)
                        keypoints_flat = keypoints.flatten()
                        
                        # 转换为tensor
                        pose_tensor = torch.tensor(keypoints_flat, dtype=torch.float32).unsqueeze(0)
                        
                        # 添加到姿态缓冲区
                        self.pose_buffer.append(pose_tensor)
                        
                        # 对当前姿态进行分类
                        result = self._classify_pose(pose_tensor)
                        if result is not None:
                            class_id, confidence = result
                            
                            # 如果置信度超过阈值，将分类结果添加到分类缓冲区
                            if confidence >= self.confidence_threshold:
                                self.class_buffer.append(class_id)
                    else:
                        print("关键点无效，跳过此帧")
                except Exception as e:
                    print(f"处理关键点时出错: {e}")
                
                # 使用多数投票确定最终分类结果
                majority_result = self._get_majority_class()
                if majority_result is not None:
                    majority_class, vote_ratio = majority_result
                    
                    # 在画面上显示当前识别情况
                    if majority_class is not None:
                        animal_name = self.class_to_animal[majority_class]
                        cv2.putText(output_frame, f"Detected: {animal_name}", (10, 30), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(output_frame, f"Confidence: {vote_ratio:.2f}", (10, 70), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        
                        # 如果是新匹配的动物姿势，更新当前匹配
                        if self.current_match != majority_class:
                            self.current_match = majority_class
                            self.match_start_time = time.time()
                            print(f"识别到: {animal_name}, 置信度: {vote_ratio:.2f}")
                    else:
                        # 显示收集进度
                        progress = min(len(self.class_buffer) / self.min_frames_required, 1.0)
                        cv2.putText(output_frame, "Recognizing...", (10, 30), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(output_frame, f"Data collection: {int(progress*100)}%", (10, 70), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(output_frame, "No person detected", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 显示匹配的动效
            if self.current_match is not None and time.time() - self.match_start_time < self.display_duration:
                # 获取当前动效帧
                animation = self.animations[self.current_match]
                frame_idx = int((time.time() - self.match_start_time) * 10) % len(animation)
                anim_frame = cv2.resize(animation[frame_idx], (200, 200))
                
                # 使用改进的透明叠加方法
                output_frame = self._overlay_transparent(
                    output_frame, 
                    anim_frame, 
                    output_frame.shape[1]-210, 
                    10
                )
                
                # 显示动物名称
                animal_name = self.class_to_animal[self.current_match]
                cv2.putText(output_frame, f"{animal_name} Form", 
                            (output_frame.shape[1]-150, 230), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 显示控制提示
            cv2.putText(output_frame, "P: Pause/Resume | R: Reset Buffer", (10, output_frame.shape[0] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        except Exception as e:
            print(f"处理帧时出错: {e}")
            import traceback
            traceback.print_exc()
            
            # 显示错误信息
            height, width = output_frame.shape[:2]
            cv2.putText(output_frame, "Processing Error", (width//2 - 80, height//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        return output_frame
    
    def run(self):
        """从摄像头运行识别程序"""
        # 打开摄像头
        cap = cv2.VideoCapture(0)  # 0是默认摄像头
        
        if not cap.isOpened():
            print("错误：无法打开摄像头")
            return
        
        print("\n五禽戏动作识别系统已准备就绪")
        print("-------------------------------")
        print("控制指南:")
        print(" - 按 'S' 键开始检测")
        print(" - 按 'P' 键暂停/继续检测")
        print(" - 按 'R' 键重置缓冲区")
        print(" - 按 'ESC' 键退出程序")
        print("-------------------------------")
        
        # 创建窗口
        cv2.namedWindow('Five Animals Qigong Recognition', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Five Animals Qigong Recognition', 1280, 720)
        
        try:
            while True:
                # 读取一帧
                ret, frame = cap.read()
                if not ret:
                    print("无法读取摄像头")
                    break
                
                # 处理这一帧
                output = self.process_frame(frame)
                
                # 显示结果
                cv2.imshow('Five Animals Qigong Recognition', output)
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                
                # ESC键: 退出
                if key == 27:
                    print("用户退出程序")
                    break
                    
                # S键: 开始
                elif key == ord('s') or key == ord('S'):
                    if not self.is_detecting:
                        self.is_detecting = True
                        print("开始检测用户动作")
                        # 清空缓冲区
                        self.pose_buffer.clear()
                        self.class_buffer.clear()
                        self.current_match = None
                        self.confidence_history.clear()
                
                # P键: 暂停/继续
                elif key == ord('p') or key == ord('P'):
                    self.is_detecting = not self.is_detecting
                    if self.is_detecting:
                        print("继续检测")
                    else:
                        print("暂停检测")
                
                # R键: 重置
                elif key == ord('r') or key == ord('R'):
                    print("重置缓冲区")
                    self.pose_buffer.clear()
                    self.class_buffer.clear()
                    self.current_match = None
                    self.confidence_history.clear()
                
        except Exception as e:
            print(f"发生错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("程序已关闭")

# 主程序入口
if __name__ == "__main__":
    print("初始化五禽戏动作识别系统...")
    app = FiveAnimalsExercise()
    app.run()