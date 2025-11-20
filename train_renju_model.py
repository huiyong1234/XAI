# -*- coding: utf-8 -*-
import pickle
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import os

# --- 상수 정의 ---
DATA_DIR = 'renju_data'  # 새로운 데이터 폴더
BOARD_SIZE = 15
NUM_CLASSES = BOARD_SIZE * BOARD_SIZE
MODEL_PATH = 'best_renju_model.pth' # 새 모델 파일 이름
RESULT_IMAGE_PATH = 'renju_training_result.png' # 새 결과 이미지 파일 이름

# --- 1. 데이터 로딩 및 증강 (renju_data에 맞게 수정) ---

class RenjuDataset(Dataset):
    """
    'renju_data' 폴더의 .pkl 파일에서 기보 데이터를 로드하고 Pytorch Tensor로 변환하는 커스텀 데이터셋.
    데이터 증강(좌우/상하 반전, 회전)을 포함합니다.
    """
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        board_state, action, winner = self.data[idx]
        
        # Board state (list[list])를 (2, 15, 15) 크기의 Tensor로 변환
        # 원본 데이터: 흑=1, 백=2, 빈칸=0
        # 모델 입력: 채널0=흑돌(1), 채널1=백돌(1)
        board_np = np.array(board_state, dtype=np.float32)
        state_tensor = np.stack([
            (board_np == 1).astype(np.float32), # 흑돌(1) 위치
            (board_np == 2).astype(np.float32)  # 백돌(2) 위치
        ])
        state_tensor = torch.from_numpy(state_tensor)

        # 정답(Label)을 0~224 사이의 정수로 변환
        move_x, move_y = action
        label = move_y * BOARD_SIZE + move_x

        # 데이터 증강 적용
        if self.transform:
            state_tensor, label = self.transform(state_tensor, label)

        return state_tensor, torch.tensor(label, dtype=torch.long)

# --- 데이터 증강을 위한 커스텀 Transform 클래스 ---

class RandomFlip:
    """보드와 레이블을 수평 또는 수직으로 뒤집습니다."""
    def __call__(self, board, label):
        # 수평 뒤집기
        if random.random() < 0.5:
            board = torch.flip(board, [2])
            y, x = label // BOARD_SIZE, label % BOARD_SIZE
            new_x = BOARD_SIZE - 1 - x
            label = y * BOARD_SIZE + new_x
        # 수직 뒤집기
        if random.random() < 0.5:
            board = torch.flip(board, [1])
            y, x = label // BOARD_SIZE, label % BOARD_SIZE
            new_y = BOARD_SIZE - 1 - y
            label = new_y * BOARD_SIZE + x
        return board, label

class RandomRotation:
    """보드와 레이블을 90도 단위로 회전합니다."""
    def __call__(self, board, label):
        k = random.randint(0, 3) # 0, 1, 2, 3 (0, 90, 180, 270도)
        if k > 0:
            board = torch.rot90(board, k, [1, 2])
            y, x = label // BOARD_SIZE, label % BOARD_SIZE
            for _ in range(k):
                x, y = y, BOARD_SIZE - 1 - x
            label = y * BOARD_SIZE + x
        return board, label

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, board, label):
        for t in self.transforms:
            board, label = t(board, label)
        return board, label


# --- 2. 모델 구조 정의 (ResNet 기반) ---
# 기존 train_model.py와 동일한 모델 구조 사용

class ResNetBlock(nn.Module):
    def __init__(self, num_filters):
        super(ResNetBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x):
        residual = x
        out = nn.functional.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return nn.functional.relu(out)

class ResNetPolicyNet(nn.Module):
    def __init__(self, num_resnet_blocks=4, num_filters=64):
        super(ResNetPolicyNet, self).__init__()
        self.initial_conv = nn.Conv2d(2, num_filters, kernel_size=3, padding=1)
        self.initial_bn = nn.BatchNorm2d(num_filters)
        self.resnet_blocks = nn.Sequential(*[ResNetBlock(num_filters) for _ in range(num_resnet_blocks)])
        self.policy_head_conv = nn.Conv2d(num_filters, 2, kernel_size=1)
        self.policy_head_bn = nn.BatchNorm2d(2)
        self.policy_head_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, NUM_CLASSES)

    def forward(self, x):
        out = nn.functional.relu(self.initial_bn(self.initial_conv(x)))
        out = self.resnet_blocks(out)
        out = nn.functional.relu(self.policy_head_bn(self.policy_head_conv(out)))
        out = out.view(out.size(0), -1)
        out = self.policy_head_fc(out)
        return out

# --- 3. 학습 실행 (main 함수) ---

def main():
    # --- 데이터 준비 ---
    print(f"Loading data from '{DATA_DIR}' directory...")
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found. Please run generate_renju_data.py first.")
        return
        
    all_data = []
    data_files = glob.glob(os.path.join(DATA_DIR, "*.pkl"))
    for file_path in data_files:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            # 무승부(winner=0)가 아닌 데이터만 사용
            all_data.extend([d for d in data if d[2] != 0])
            
    print(f"Loaded {len(all_data)} moves from {len(data_files)} files.")

    # 데이터를 Train/Validation으로 8:2 분할
    train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)

    # 데이터 증강 정의 (회전 추가)
    train_transforms = Compose([
        RandomFlip(),
        RandomRotation()
    ])

    train_dataset = RenjuDataset(train_data, transform=train_transforms)
    val_dataset = RenjuDataset(val_data, transform=None)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0)
    
    # --- 모델, 손실함수, 옵티마이저 설정 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 항상 새로운 모델로 시작
    model = ResNetPolicyNet(num_resnet_blocks=5, num_filters=128).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

    # --- 학습 루프 ---
    num_epochs = 15
    best_val_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    print("Starting model training with new renju data...")
    for epoch in range(num_epochs):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for inputs, labels in train_pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            train_pbar.set_postfix({'loss': (train_loss / train_total), 'acc': (train_correct / train_total)})

        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        scheduler.step()

        avg_train_loss = train_loss / train_total
        avg_train_acc = train_correct / train_total
        avg_val_loss = val_loss / val_total
        avg_val_acc = val_correct / val_total
        
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        print(f"\nEpoch {epoch+1}/{num_epochs} Summary: "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.4f} | "
              f"Val Loss: {avg_val_loss:.4f}, Val Acc: {avg_val_acc:.4f}")
              
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"Best model saved to {MODEL_PATH} with validation accuracy: {best_val_acc:.4f}")
            
    print("\nTraining finished.")
    
    print(f"Saving training result graph to {RESULT_IMAGE_PATH}...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
    fig.suptitle('Training Results (Renju Data)')
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.legend(); ax1.grid(True)
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Validation Accuracy')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.legend(); ax2.grid(True)
    plt.savefig(RESULT_IMAGE_PATH)
    print("Graph saved successfully.")

if __name__ == '__main__':
    main()
