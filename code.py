# 引入需要的库
import os
import cv2
import random
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image


from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 设置随机数
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 检查数据集
BASE_DIR = "/data1/lzf/homework/brain/brisc2025"
cls_train_dir = os.path.join(BASE_DIR, "classification_task", "train")
cls_test_dir = os.path.join(BASE_DIR, "classification_task", "test")
print("\n=== PATH CHECKS ===")
print("cls_train_dir exists:", os.path.exists(cls_train_dir))
print("cls_test_dir exists:", os.path.exists(cls_test_dir))
print("\n=== CLASSIFICATION CLASSES ===")
print("Train classes:", os.listdir(cls_train_dir))
print("TEST classes  :", os.listdir(cls_test_dir))

# 生成文字标签和数字的对应
cls_names = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
class_to_idx = {cls: idx for idx, cls in enumerate(cls_names)}
idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}
print("Class mapping:", class_to_idx)

# 构建数据集类
class ClassificationDataset(Dataset):
    def __init__(self, root_dir, class_to_idx, transforms):
        self.root_dir = root_dir
        self.class_to_idx = class_to_idx
        self.transforms = transforms
        
        self.samples = []
        for cls_name in os.listdir(root_dir):
            cls_path = os.path.join(root_dir, cls_name)
            for img_name in os.listdir(cls_path):
                self.samples.append((cls_name, img_name))

    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        cls_name, img_name = self.samples[idx]
        img_path = os.path.join(self.root_dir, cls_name, img_name)

        # Load image
        # img = cv2.imread(img_path)
        # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # img = cv2.resize(img, self.img_size)
        img = Image.open(img_path).convert("RGB")
        
        if self.transforms:
            img = self.transforms(img)
        else:
            img = img # 不对
        label = self.class_to_idx[cls_name]

        return img, label
    
    train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p = 0.1),
    transforms.RandomVerticalFlip(p = 0.1),   
    transforms.ToTensor(), # 会把0-255的值归一化到0-1，且把shape从(H, W, C)变为(C, H, W)
])
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dataset = ClassificationDataset(root_dir=cls_train_dir, class_to_idx=class_to_idx, transforms=train_transform)
test_dataset = ClassificationDataset(root_dir=cls_test_dir, class_to_idx=class_to_idx, transforms=test_transform)

# 简单的cnn网络
class AlexNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=11, stride=4, padding=2),  # Conv1
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # MaxPool1
            nn.Conv2d(64, 192, kernel_size=5, padding=2),  # Conv2
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # MaxPool2
            nn.Conv2d(192, 384, kernel_size=3, padding=1),  # Conv3
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),  # Conv4
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),  # Conv5
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # MaxPool3
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),  # Dropout for regularization
            nn.Linear(256 * 6 * 6, 4096),  # FC1
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),  # Dropout for regularization
            nn.Linear(4096, 4096),  # FC2
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),  # FC3 (output layer)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
# 模型保存与加载函数
def save_model(model, model_path, optimizer=None, epoch=None):
    # 保存模型的状态字典
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
        'epoch': epoch if epoch else None
    }
    
    torch.save(checkpoint, model_path)
    print(f'Model saved to {model_path}')

def load_model(model, model_path, optimizer=None):
    # 加载模型
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    print(f'Model loaded from {model_path}')
    return model, optimizer, epoch

# 超参数准备
model_save_path = "./model"
if not os.path.exists(model_save_path):
    os.makedirs(model_save_path)

epoch_total = 10 # 总共训练的epoch数
batch_size = 32 # 每个batch的大小
learning_rate = 0.001   # 学习率
in_channels = 3
num_classes = 4

# 实例化dataloader、模型、损失函数、优化器、学习率调整计划
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = AlexNet(in_channels, num_classes).to(device)
softmax_layer = nn.Softmax(dim=1)
criterion = nn.CrossEntropyLoss() # 交叉熵损失函数，弄清楚这个函数的输入（Logits 还是 概率）和输出
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# 训练过程
def train(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad() # 梯度清零
        
        outputs = model(inputs) # 前向传播
        loss = criterion(outputs, labels) # 计算损失
        loss.backward() # 反向传播
        optimizer.step() # 更新参数
        
        running_loss += loss.item() # 累加损失
        outputs = torch.softmax(outputs, dim=1) # 计算概率
        
        _, preds = torch.max(outputs, 1) # 预测类别
        all_labels.extend(labels.cpu().numpy()) # 真实标签
        all_preds.extend(preds.cpu().numpy()) # 预测标签
    
    epoch_loss = running_loss / len(train_loader)
    
    # 计算分类指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return epoch_loss, accuracy, precision, recall, f1

def test(model, test_loader, criterion, device):
    model.eval() # 切换到评估模式
    running_loss = 0.0
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs) # 前向传播
            loss = criterion(outputs, labels) # 计算损失
            
            running_loss += loss.item() # 累加损失
            outputs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1) 
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    
    epoch_loss = running_loss / len(test_loader)
    
    # 计算分类指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return epoch_loss, accuracy, precision, recall, f1
    
    best_test_acc = 0.0

# 开始训练前
start_epoch = 0
resume_from_checkpoint=True
if resume_from_checkpoint:  # 如果有checkpoint要恢复
    model, optimizer, start_epoch = load_model(model, checkpoint_path, optimizer)

for epoch in range(start_epoch,epoch_total):
    start_time = time.time()
    train_loss, train_acc, train_precision, train_recall, train_f1 = train(model, train_loader, criterion, optimizer, device)
    lr_scheduler.step()
    test_loss, test_acc, test_precision, test_recall, test_f1 = test(model, test_loader, criterion, device)
    print(f'Epoch {epoch+1}/{epoch_total}')
    print(f'Train loss: {train_loss:.4f}, accuracy: {train_acc:.4f}, precision: {train_precision:.4f}, recall: {train_recall:.4f}, f1: {train_f1:.4f}')
    print(f'Test loss: {test_loss:.4f}, accuracy: {test_acc:.4f}, precision: {test_precision:.4f}, recall: {test_recall:.4f}, f1: {test_f1:.4f}')
    print(f'Time: {time.time()-start_time:.2f}s')
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        save_model(model, os.path.join(model_save_path, 'best_model.pth'), optimizer, epoch)
print("Best test accuracy: ", best_test_acc)
print("Training completed")
resume_from_checkpoint=False
    