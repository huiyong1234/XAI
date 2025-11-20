import io
import base64
import json
import os
import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from flask import Flask, render_template, request, jsonify
from captum.attr import LayerGradCam
import matplotlib
import matplotlib.pyplot as plt

# 서버에서 GUI 창이 뜨지 않도록 설정 (에러 방지)
matplotlib.use('Agg')

app = Flask(__name__)

# -------------------------------------------------------
# [중요] 모델 구조 정의
# 학습(train_model.py) 때 사용한 모델 클래스와 똑같아야 합니다.
# -------------------------------------------------------
BOARD_SIZE = 15
NUM_CLASSES = BOARD_SIZE * BOARD_SIZE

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
    """ResNet 블록을 사용한 오목 정책 네트워크"""
    def __init__(self, num_resnet_blocks=5, num_filters=128):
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

# -------------------------------------------------------
# 모델 로드 및 초기화
# -------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# train_model.py와 동일하게 num_resnet_blocks=4 로 설정
model = ResNetPolicyNet(num_resnet_blocks=5, num_filters=128).to(device)

try:
    # 스크립트의 절대 경로를 기준으로 모델 파일 경로를 만듭니다.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'best_model.pth')
    
    # map_location='cpu'는 서버에 GPU가 없을 경우를 대비함
    # weights_only=True는 보안 경고(FutureWarning)를 해결하고 안전하게 가중치만 로드합니다.
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    print(f"✅ 모델 로드 성공: {model_path}")
except Exception as e:
    error_message = f"⚠️ 모델 로드 실패: {e}\n"
    error_message += traceback.format_exc()
    print(error_message)
    # 오류를 파일에 기록
    with open("error.log", "w", encoding="utf-8") as f:
        f.write(error_message)
    print("임의의 가중치로 시작합니다 (테스트용)")
    print("상세한 오류 내용을 error.log 파일에 저장했으니, 해당 파일을 확인해주세요.")

model.eval()

# XAI 분석 도구 설정 (마지막 컨볼루션 레이어 타겟팅)
# 마지막 ResNet 블록의 마지막 conv layer를 타겟으로 지정
target_layer = model.policy_head_conv
cam = LayerGradCam(model, target_layer)

# -------------------------------------------------------
# 게임 상태 관리 (간단하게 전역 변수 사용)
# -------------------------------------------------------
board = np.zeros((15, 15), dtype=int) # 0:빈칸, 1:흑(사용자), -1:백(AI)

# --- Gomoku Rules Engine (Start) ---

DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]  # H, V, D\, D/

def _is_valid(y, x):
    """Helper to check if coordinates are on the board."""
    return 0 <= y < 15 and 0 <= x < 15

def _count_unbroken_line(board, y, x, dy, dx, color):
    """Counts continuous stones from a point in a given direction."""
    count = 0
    for i in range(1, 6): # Check up to 5 stones away
        ny, nx = y + i * dy, x + i * dx
        if _is_valid(ny, nx) and board[ny, nx] == color:
            count += 1
        else:
            break
    return count



def _get_line_stones(board, y, x, dy, dx, color):
    """Counts stones in a line and returns their coordinates."""
    stones = []
    # Positive direction
    for i in range(1, 5):
        ny, nx = y + i * dy, x + i * dx
        if _is_valid(ny, nx) and board[ny, nx] == color:
            stones.append((ny, nx))
        else:
            break
    # Negative direction
    for i in range(1, 5):
        ny, nx = y - i * dy, x - i * dx
        if _is_valid(ny, nx) and board[ny, nx] == color:
            stones.append((ny, nx))
        else:
            break
    return stones

def find_urgent_move(board):
    """
    Finds urgent moves for AI (White, -1) to win or to block Human's (Black, 1) win.
    Returns: (move_to_make, threat_stones_coords)
    """
    ai_color = -1
    human_color = 1

    # Priority 1: AI (White) can make 5 in a row and win.
    for r in range(15):
        for c in range(15):
            if board[r, c] == 0:
                board[r, c] = ai_color # Temporarily place AI stone
                for dy, dx in DIRECTIONS:
                    stones = _get_line_stones(board, r, c, dy, dx, ai_color)
                    if len(stones) + 1 >= 5: # AI can win with 5 or more
                        board[r, c] = 0 # Revert
                        return (r, c), stones
                board[r, c] = 0

    # Priority 2: Human (Black) is about to make 5 in a row. Block it.
    for r in range(15):
        for c in range(15):
            if board[r, c] == 0:
                board[r, c] = human_color # Temporarily place Human stone
                for dy, dx in DIRECTIONS:
                    stones = _get_line_stones(board, r, c, dy, dx, human_color)
                    if len(stones) + 1 >= 5: # Block potential 5 or overline
                        board[r, c] = 0 # Revert
                        return (r, c), stones
                board[r, c] = 0

    # Priority 3: Human (Black) has an open four. Block it.
    for r in range(15):
        for c in range(15):
            if board[r, c] == 0:
                board[r, c] = human_color # Place a temporary stone to check
                for dy, dx in DIRECTIONS:
                    pos_stones = []
                    for i in range(1, 4):
                        ny, nx = r + i*dy, c + i*dx
                        if _is_valid(ny, nx) and board[ny,nx] == human_color: pos_stones.append((ny,nx))
                        else: break
                    neg_stones = []
                    for i in range(1, 4):
                        ny, nx = r - i*dy, c - i*dx
                        if _is_valid(ny, nx) and board[ny,nx] == human_color: neg_stones.append((ny,nx))
                        else: break
                    
                    if len(pos_stones) + len(neg_stones) + 1 == 4:
                        end1_y, end1_x = r + (len(pos_stones) + 1) * dy, c + (len(pos_stones) + 1) * dx
                        end2_y, end2_x = r - (len(neg_stones) + 1) * dy, c - (len(neg_stones) + 1) * dx
                        if _is_valid(end1_y, end1_x) and board[end1_y, end1_x] == 0 and \
                           _is_valid(end2_y, end2_x) and board[end2_y, end2_x] == 0:
                            board[r,c] = 0
                            return (r,c), pos_stones + neg_stones
                board[r, c] = 0
    
    return None, []


def is_forbidden_move(board, y, x):
    """
    Checks for Renju forbidden moves for Black (1): Overlines, 3-3, and 4-4.
    This implementation checks for unbroken lines.
    """
    if not _is_valid(y, x) or board[y, x] != 0:
        return False

    board[y, x] = 1  # Temporarily place the stone

    fours = 0
    threes = 0

    for dy, dx in DIRECTIONS:
        # Overline check is definitive
        line_len = 1 + _count_unbroken_line(board, y, x, dy, dx, 1) + _count_unbroken_line(board, y, x, -dy, -dx, 1)
        if line_len >= 6:
            board[y, x] = 0
            return True

        pos_count = _count_unbroken_line(board, y, x, dy, dx, 1)
        neg_count = _count_unbroken_line(board, y, x, -dy, -dx, 1)
        total_len = 1 + pos_count + neg_count

        end1_y, end1_x = y + (pos_count + 1) * dy, x + (pos_count + 1) * dx
        end2_y, end2_x = y - (neg_count + 1) * dy, x - (neg_count + 1) * dx
        
        is_end1_open = _is_valid(end1_y, end1_x) and board[end1_y, end1_x] == 0
        is_end2_open = _is_valid(end2_y, end2_x) and board[end2_y, end2_x] == 0

        # A move that creates a 5 is a winning move, not a forbidden one.
        if total_len == 5:
            continue

        # Check for "Four"
        if total_len == 4:
            if is_end1_open or is_end2_open:
                fours += 1
        
        # Check for "Open Three"
        elif total_len == 3:
            if is_end1_open and is_end2_open:
                threes += 1
    
    board[y, x] = 0  # Revert the temporary stone
    
    if fours >= 2 or threes >= 2:
        return True

    return False


def check_winner(board):
    """Checks for a winner (5 in a row)."""
    for r in range(15):
        for c in range(15):
            if board[r, c] == 0: continue
            color = board[r, c]
            for dr, dc in DIRECTIONS:
                count = 1 + _count_unbroken_line(board, r, c, dr, dc, color) + _count_unbroken_line(board, r, c, -dr, -dc, color)
                
                # Black wins only with exactly 5. White can win with overlines.
                if count == 5:
                    return int(color)
                if color == -1 and count > 5:
                    return int(color)
    return 0

# --- Gomoku Rules Engine (End) ---

@app.route('/forbidden_moves', methods=['GET'])
def get_forbidden_moves():
    """
    Calculates and returns all forbidden move positions for Black.
    """
    global board
    forbidden_list = []
    # Iterate over all empty cells
    for r in range(15):
        for c in range(15):
            if board[r, c] == 0:
                if is_forbidden_move(board, r, c):
                    # NOTE: returns as [y, x] which is [row, col]
                    forbidden_list.append([r, c])
    return jsonify({'forbidden': forbidden_list})

@app.route('/')
def index():
    """메인 게임 화면"""
    global board
    board = np.zeros((15, 15), dtype=int) # 게임 접속 시 보드 초기화
    return render_template('index.html')

@app.route('/move', methods=['POST'])
def move():
    """사용자가 돌을 두면 AI가 응수하고 XAI 히트맵 반환"""
    global board
    try:
        data = request.json
        user_x, user_y = data['x'], data['y']

        # 금수인지 확인 (사용자는 흑돌)
        if is_forbidden_move(board, user_y, user_x):
            return jsonify({'error': '금수입니다. 해당 위치에는 둘 수 없습니다.'})

        # 1. 사용자 착수 (흑돌 = 1)
        if board[user_y, user_x] != 0:
            return jsonify({'error': '이미 돌이 있습니다.'})
        board[user_y, user_x] = 1

        # 승리 체크
        winner = check_winner(board)
        if winner:
            return jsonify({'win': winner, 'ai_move': None, 'heatmap': None})

        # 2. AI 착수 결정 (규칙 기반 우선)
        ai_move, threat_stones = find_urgent_move(board)
        heatmap_np = np.zeros((15, 15))
        viz_method = "N/A"
        ai_y, ai_x = -1, -1

        if ai_move:
            # Case A: 규칙 기반으로 긴급한 수를 둠
            viz_method = "Rule-based"
            ai_y, ai_x = ai_move
            
            # 히트맵 수동 생성: 위협이 된 돌들과, AI가 막은 위치를 하이라이트
            heatmap_np[ai_y, ai_x] = 1.0 # AI가 둔 수
            for r, c in threat_stones:
                heatmap_np[r, c] = 0.8 # 위협이 된 상대 돌 (살짝 다른 값으로)
            
            print(f"AI Move (Rule-based): ({ai_y}, {ai_x}) to block {threat_stones}")

        else:
            # Case B: 모델 기반으로 수를 둠
            input_tensor = torch.zeros((1, 2, 15, 15), device=device)
            input_tensor[0, 0] = torch.from_numpy((board == 1).astype(np.float32))
            input_tensor[0, 1] = torch.from_numpy((board == -1).astype(np.float32))
            input_tensor.requires_grad = True
            
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            
            mask = torch.from_numpy((board != 0).flatten()).to(device)
            probs[0][mask] = 0
            
            # AI가 금수를 두지 않도록 필터링 (AI가 흑일 경우 대비)
            # 현재는 AI가 백(-1)이지만, 만약을 위해 로직 추가
            # 이 부분은 현재 시나리오에서는 실행되지 않음
            # ai_player_color = -1
            # if ai_player_color == 1:
            #    forbidden_moves = get_forbidden_moves(board)
            #    for f_y, f_x in forbidden_moves:
            #        probs[0][f_y * 15 + f_x] = 0
            
            max_prob_tensor, ai_move_idx_tensor = torch.max(probs, dim=1)
            ai_move_idx = ai_move_idx_tensor.item()
            max_prob = max_prob_tensor.item()
            ai_y, ai_x = divmod(ai_move_idx, 15)

            # 확신도 기반 시각화 분기
            if max_prob < 0.15:
                viz_method = f"Probability Map (Confidence: {max_prob:.2%})"
                heatmap_np = probs.squeeze().cpu().detach().numpy().reshape(15, 15)
            else:
                viz_method = f"Grad-CAM (Confidence: {max_prob:.2%})"
                attr = cam.attribute(input_tensor, target=ai_move_idx)
                upsampled_attr = LayerGradCam.interpolate(attr, (15, 15))
                heatmap_np = upsampled_attr.sum(dim=1).squeeze().cpu().detach().numpy()
                heatmap_np = np.maximum(heatmap_np, 0)
                if np.max(heatmap_np) > 0:
                    positive_values = heatmap_np[heatmap_np > 0]
                    threshold = np.percentile(positive_values, 60)
                    heatmap_np[heatmap_np < threshold] = 0
            
            print(f"AI Move (Model-based): ({ai_y}, {ai_x}), Viz: {viz_method}")

        # 공통 히트맵 후처리
        if np.max(heatmap_np) > 0:
            heatmap_np /= np.max(heatmap_np)

        # 5. 히트맵 이미지 생성
        plt.figure(figsize=(4, 4))
        plt.imshow(heatmap_np, cmap='Reds', interpolation='nearest', alpha=0.6)
        plt.axis('off')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, transparent=True)
        plt.close()
        buf.seek(0)
        heatmap_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        # 6. AI 착수 반영 (백돌 = -1)
        board[ai_y, ai_x] = -1
        
        winner = check_winner(board)

        return jsonify({
            'ai_move': [ai_x, ai_y],
            'heatmap': heatmap_base64,
            'win': winner
        })
    except Exception as e:
        error_message = f"⚠️ /move 엔드포인트에서 오류 발생: {e}\n"
        error_message += traceback.format_exc()
        print(error_message)
        with open("error.log", "w", encoding="utf-8") as f:
            f.write(error_message)
        return "Internal Server Error", 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)