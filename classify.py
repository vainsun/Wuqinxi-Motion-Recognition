# import os
# import cv2
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset
# from ultralytics import YOLO
# import numpy as np
# from sklearn.model_selection import train_test_split

# # 导入 YOLOv8 预训练模型
# model = YOLO('yolov8n-pose.pt')

# # 设置图像数据集路径
# IMG_DIR = 'class-datasets/five-animals-qigong-dataset'

# # 初始化用于存储关键点和标签的列表
# keypoints_data = []
# labels = []

# # 遍历五禽戏动作类别目录，提取每个类别的图像文件并处理
# for class_index, class_dir in enumerate(os.listdir(IMG_DIR)):
#     for img_file in os.listdir(os.path.join(IMG_DIR, class_dir)):
#         img_path = os.path.join(IMG_DIR, class_dir, img_file)
#         image = cv2.imread(img_path)

#         # 使用 YOLOv8 提取人体关键点
#         results = model(image)
#         keypoints = results[0].keypoints

#         if keypoints is not None:
#             # 将关键点平铺为一维数组
#             flattened_keypoints = keypoints.data[0].flatten().cpu().numpy()
#             keypoints_data.append(flattened_keypoints)

#             # 添加对应的标签
#             labels.append(class_index)
#             # 在这里打印关键点形状
#             print(flattened_keypoints.shape)

# # 转换为 numpy 数组
# keypoints_data = np.array(keypoints_data)
# labels = np.array(labels)

# # 将数据集拆分为训练集和验证集
# X_train, X_val, y_train, y_val = train_test_split(keypoints_data, labels, test_size=0.2, random_state=42)

# # 转换为 PyTorch 张量
# X_train = torch.tensor(X_train, dtype=torch.float32)
# y_train = torch.tensor(y_train, dtype=torch.long)
# X_val = torch.tensor(X_val, dtype=torch.float32)
# y_val = torch.tensor(y_val, dtype=torch.long)

# # 创建 PyTorch 数据集和数据加载器
# train_dataset = TensorDataset(X_train, y_train)
# val_dataset = TensorDataset(X_val, y_val)
# train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# # 定义简单的 MLP 模型，用于姿势分类
# class PoseClassificationMLP(nn.Module):
#     def __init__(self):
#         super(PoseClassificationMLP, self).__init__()
#         self.fc1 = nn.Linear(51, 256)  # 输入是 51 个关键点坐标
#         self.fc2 = nn.Linear(256, 5)   # 输出是五个类别

#     def forward(self, x):
#         x = torch.relu(self.fc1(x))
#         x = self.fc2(x)
#         return x

# # 实例化模型、损失函数和优化器
# model = PoseClassificationMLP()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# loss_fn = nn.CrossEntropyLoss()

# # 训练和验证循环
# for epoch in range(20):
#     model.train()  # 切换到训练模式
#     train_loss = 0
#     for batch_X, batch_y in train_loader:
#         optimizer.zero_grad()
#         predictions = model(batch_X)
#         loss = loss_fn(predictions, batch_y)
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item()
    
#     # 验证模型
#     model.eval()  # 切换到评估模式
#     val_loss = 0
#     correct = 0
#     with torch.no_grad():
#         for val_X, val_y in val_loader:
#             val_predictions = model(val_X)
#             val_loss += loss_fn(val_predictions, val_y).item()
#             correct += (val_predictions.argmax(dim=1) == val_y).sum().item()

#     # 输出每个 epoch 的训练损失和验证准确率
#     print(f'Epoch {epoch + 1}, Train Loss: {train_loss / len(train_loader)}, '
#           f'Validation Loss: {val_loss / len(val_loader)}, '
#           f'Accuracy: {correct / len(val_loader.dataset)}')

# # 保存模型参数
# torch.save(model.state_dict(), 'pose_classifier.pt')
import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from ultralytics import YOLO
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
import random
import time
from tqdm import tqdm  # 进度条库，如果没有请先安装：pip install tqdm

# 设置随机种子，确保结果可重现
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    print(f"随机种子已设置为 {seed}")

set_seed()

# 检查CUDA是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 导入 YOLOv8 预训练模型
print("加载 YOLOv8 模型...")
model = YOLO('yolov8n-pose.pt')

# 设置图像数据集路径
IMG_DIR = 'class-datasets/five-animals-qigong-dataset'

# 定义动物名称对应关系，方便显示
animal_names = {
    0: "虎式",
    1: "鹿式",
    2: "熊式",
    3: "猿式",
    4: "鸟式"
}

# 数据增强函数 - 为关键点添加微小偏移
def augment_keypoints(keypoints, max_shift=0.02):
    """为关键点添加随机偏移以增强数据集"""
    augmented = keypoints.copy()
    # 只对坐标添加偏移，不对置信度增加噪声
    for i in range(0, len(keypoints), 3):
        augmented[i] += np.random.uniform(-max_shift, max_shift)     # x坐标
        augmented[i+1] += np.random.uniform(-max_shift, max_shift)   # y坐标
    return augmented

# 关键点缩放函数 - 使关键点坐标标准化
def normalize_keypoints(keypoints):
    """将关键点坐标归一化到[0,1]范围"""
    normalized = keypoints.copy()
    
    # 提取x和y坐标
    x_coords = normalized[0::3]  # 每3个取1个，从0开始
    y_coords = normalized[1::3]  # 每3个取1个，从1开始
    
    # 计算坐标范围
    x_min, x_max = np.min(x_coords), np.max(x_coords)
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    
    x_range = x_max - x_min
    y_range = y_max - y_min
    
    # 防止除以零
    if x_range == 0: x_range = 1
    if y_range == 0: y_range = 1
    
    # 归一化坐标
    for i in range(0, len(normalized), 3):
        normalized[i] = (normalized[i] - x_min) / x_range     # 归一化x坐标
        normalized[i+1] = (normalized[i+1] - y_min) / y_range  # 归一化y坐标
    
    return normalized

# 数据收集和预处理
print("开始处理数据集...")
keypoints_data = []
labels = []
failed_images = []
class_counts = {}

# 遍历五禽戏动作类别目录，提取每个类别的图像文件并处理
for class_index, class_dir in enumerate(sorted(os.listdir(IMG_DIR))):
    class_path = os.path.join(IMG_DIR, class_dir)
    if not os.path.isdir(class_path):
        continue
        
    # 初始化该类别的计数
    class_counts[class_index] = 0
    animal_name = animal_names.get(class_index, f"类别{class_index}")
    print(f"处理{animal_name}图像...")
    
    for img_file in tqdm(os.listdir(class_path)):
        img_path = os.path.join(class_path, img_file)
        try:
            image = cv2.imread(img_path)
            if image is None:
                failed_images.append(img_path)
                continue
                
            # 使用 YOLOv8 提取人体关键点
            results = model(image)
            keypoints = results[0].keypoints
            
            if keypoints.data.shape[0] > 0:
                # 将关键点平铺为一维数组
                flattened_keypoints = keypoints.data[0].flatten().cpu().numpy()
                
                # 归一化关键点坐标
                normalized_keypoints = normalize_keypoints(flattened_keypoints)
                keypoints_data.append(normalized_keypoints)
                
                # 添加对应的标签
                labels.append(class_index)
                class_counts[class_index] += 1
                
                # 数据增强 - 为每个姿势生成多个略微不同的样本
                for _ in range(3):  # 每个原始姿势生成3个增强样本
                    augmented = augment_keypoints(normalized_keypoints)
                    keypoints_data.append(augmented)
                    labels.append(class_index)
                    class_counts[class_index] += 1
        except Exception as e:
            print(f"处理图像 {img_path} 时出错: {e}")
            failed_images.append(img_path)

# 统计数据集情况
print("\n数据集统计:")
for class_idx, count in class_counts.items():
    animal_name = animal_names.get(class_idx, f"类别{class_idx}")
    print(f"{animal_name}: {count}个样本")
    
print(f"失败的图像数量: {len(failed_images)}")
if failed_images:
    print("前几个失败的图像:")
    for img in failed_images[:5]:
        print(f" - {img}")

# 转换为 numpy 数组
keypoints_data = np.array(keypoints_data, dtype=np.float32)
labels = np.array(labels, dtype=np.int64)

print(f"数据集大小: {len(keypoints_data)}个样本")
print(f"关键点维度: {keypoints_data.shape[1]}")

# 将数据集拆分为训练集、验证集和测试集
X_train, X_temp, y_train, y_temp = train_test_split(
    keypoints_data, labels, test_size=0.3, random_state=42, stratify=labels
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"训练集: {len(X_train)}个样本")
print(f"验证集: {len(X_val)}个样本")
print(f"测试集: {len(X_test)}个样本")

# 转换为 PyTorch 张量
X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.long).to(device)
X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val = torch.tensor(y_val, dtype=torch.long).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.long).to(device)

# 创建 PyTorch 数据集和数据加载器
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 定义改进的 MLP 模型，更深层次的网络结构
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

# 实例化改进的模型、损失函数和优化器
model = ImprovedPoseClassificationMLP().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
loss_fn = nn.CrossEntropyLoss()

# 学习率调度器 - 当验证损失停止改善时降低学习率
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

# 早停机制函数
def early_stopping(val_losses, patience=10, min_delta=0.01):
    """
    如果验证损失在patience个epoch内未显著改善，返回True
    """
    if len(val_losses) < patience + 1:
        return False
    
    # 检查最近patience个值是否有显著改善
    recent_min = min(val_losses[-patience:])
    if val_losses[-patience-1] - recent_min > min_delta:
        return False  # 有改善，继续训练
    
    return True  # 无显著改善，停止训练

# 训练和验证循环
num_epochs = 100  # 设置最大轮次，但会用早停机制
training_history = {
    'train_loss': [],
    'val_loss': [],
    'train_acc': [],
    'val_acc': []
}

best_val_acc = 0
best_model_state = None
es_counter = 0
patience = 15  # 早停耐心值

print("\n开始训练模型...")
start_time = time.time()

for epoch in range(num_epochs):
    # 训练阶段
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    for batch_X, batch_y in train_loader:
        # 前向传播
        predictions = model(batch_X)
        loss = loss_fn(predictions, batch_y)
        
        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算训练精度
        _, predicted = torch.max(predictions, 1)
        train_total += batch_y.size(0)
        train_correct += (predicted == batch_y).sum().item()
        
        train_loss += loss.item()
    
    train_acc = train_correct / train_total
    avg_train_loss = train_loss / len(train_loader)
    
    # 验证阶段
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for val_X, val_y in val_loader:
            val_predictions = model(val_X)
            batch_loss = loss_fn(val_predictions, val_y)
            val_loss += batch_loss.item()
            
            _, predicted = torch.max(val_predictions, 1)
            val_total += val_y.size(0)
            val_correct += (predicted == val_y).sum().item()
    
    val_acc = val_correct / val_total
    avg_val_loss = val_loss / len(val_loader)
    
    # 更新学习率调度器
    scheduler.step(avg_val_loss)
    
    # 保存训练历史
    training_history['train_loss'].append(avg_train_loss)
    training_history['val_loss'].append(avg_val_loss)
    training_history['train_acc'].append(train_acc)
    training_history['val_acc'].append(val_acc)
    
    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state = model.state_dict().copy()
        es_counter = 0
    else:
        es_counter += 1
    
    # 打印进度
    print(f'Epoch {epoch + 1}/{num_epochs}, '
          f'Train Loss: {avg_train_loss:.4f}, '
          f'Val Loss: {avg_val_loss:.4f}, '
          f'Train Acc: {train_acc:.4f}, '
          f'Val Acc: {val_acc:.4f}, '
          f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
    
    # 早停检查
    if es_counter >= patience:
        print(f"早停: 验证精度已连续{patience}个epoch未提升")
        break

training_time = time.time() - start_time
print(f"\n训练完成! 用时: {training_time:.2f}秒")
print(f"最佳验证精度: {best_val_acc:.4f}")

# 加载最佳模型
model.load_state_dict(best_model_state)

# 在测试集上评估模型
model.eval()
test_correct = 0
test_total = 0
class_correct = [0] * 5
class_total = [0] * 5

with torch.no_grad():
    for test_X, test_y in test_loader:
        test_predictions = model(test_X)
        _, predicted = torch.max(test_predictions, 1)
        test_total += test_y.size(0)
        test_correct += (predicted == test_y).sum().item()
        
        # 按类别统计准确率
        for i in range(test_y.size(0)):
            label = test_y[i].item()
            class_total[label] += 1
            if predicted[i] == test_y[i]:
                class_correct[label] += 1

test_acc = test_correct / test_total
print(f"\n测试集精度: {test_acc:.4f}")

# 打印每个类别的准确率
print("\n各类别准确率:")
for i in range(5):
    animal_name = animal_names.get(i, f"类别{i}")
    class_acc = class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    print(f"{animal_name}: {class_acc:.4f} ({class_correct[i]}/{class_total[i]})")

# 绘制训练历史
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(training_history['train_loss'], label='Train')
plt.plot(training_history['val_loss'], label='Validation')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(training_history['train_acc'], label='Train')
plt.plot(training_history['val_acc'], label='Validation')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png')
plt.close()

print("训练历史图已保存为 'training_history.png'")

# 绘制混淆矩阵
from sklearn.metrics import confusion_matrix
import seaborn as sns

y_true = []
y_pred = []

with torch.no_grad():
    for test_X, test_y in test_loader:
        outputs = model(test_X)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(test_y.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

# 创建混淆矩阵
cm = confusion_matrix(y_true, y_pred)
class_names = [animal_names.get(i, f"类别{i}") for i in range(5)]

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('混淆矩阵')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

print("混淆矩阵已保存为 'confusion_matrix.png'")

# 保存模型
torch.save(model.state_dict(), 'improved_pose_classifier.pt')
print("改进的模型已保存为 'improved_pose_classifier.pt'")

# 保存模型架构信息，便于以后加载
model_info = {
    'input_size': 51,
    'hidden_sizes': [128, 256, 128],
    'num_classes': 5,
    'dropout_rate': 0.3
}

import json
with open('model_architecture.json', 'w') as f:
    json.dump(model_info, f)
print("模型架构信息已保存为 'model_architecture.json'")
