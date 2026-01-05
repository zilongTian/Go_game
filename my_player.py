import sys
import math
import copy
import random
import time
from collections import defaultdict
from host import GO


class MCTSNode:
    __slots__ = ['go_state', 'parent', 'children', 'wins', 'visits', 'move']
    
    def __init__(self, go_state, parent=None, move=None):
        self.go_state = go_state.copy_board()  # 深拷贝独立状态
        self.parent = parent
        self.children = []
        self.wins = 0.0
        self.visits = 1e-10
        self.move = move  # 记录到达该节点的移动

class OptimizedMCTS:
    def __init__(self, iterations=200, c=1.5, timeout = 8):
        self.iterations = iterations
        self.c = c  # UCT探索系数
        self.rave_table = defaultdict(lambda: {'wins':0, 'visits':1e-10})
        self.player_piece = None
        self.timeout = timeout

    def get_input(self, current_go, piece_type):
        """主入口函数，根据当前棋盘状态决策"""
        # 动态获取当前玩家类型
        self.player_piece = piece_type
        self.start_time = time.time()

        # 天元优先策略
        if current_go.board[2][2] == 0 and current_go.valid_place_check(2, 2, self.player_piece):
            return (2, 2)
        
        root = MCTSNode(current_go)
        
        # for _ in range(self.iterations):
        while time.time() - self.start_time < self.timeout:
            node = self.select(root)
            result = self.simulate(node.go_state)
            self.backpropagate(node, result)
        
        return self.choose_best_move(root) if root.children else "PASS"

    def select(self, node):
        """选择阶段"""
        while not self.is_terminal(node.go_state):
            if not node.children:
                return self.expand(node)
            node = self.best_child(node)
        return node

    def simulate(self, go):
        """快速模拟"""
        sim_go = go.copy_board()
        for _ in range(10):  # 限制模拟深度
            if self.is_terminal(sim_go):
                break
            moves = self.get_legal_moves(sim_go)
            if not moves:
                break
            move = random.choice(moves)
            sim_go = self.apply_move(sim_go, move)
        return self.evaluate(sim_go)

    def backpropagate(self, node, result):
        """反向传播"""
        while node:
            node.visits += 1
            node.wins += result
            # RAVE更新
            # RAVE更新时保持分母安全
            if node.move:
                self.rave_table[node.move]['visits'] += 1
                self.rave_table[node.move]['wins'] += result
            node = node.parent

    def get_legal_moves(self, go):
        """动态计算合法移动"""
        current_piece = self.player_piece
        moves = []
        for i in range(5):
            for j in range(5):
                if go.board[i][j] == 0 and go.valid_place_check(i, j, current_piece):
                    moves.append((i, j))
        return moves or ["PASS"]

    def apply_move(self, original_go, move):
        """精确实现落子逻辑"""
        new_go = original_go.copy_board()
        current_piece = 1 if original_go.X_move else 2
        
        if move == "PASS":
            new_go.previous_board = copy.deepcopy(new_go.board)
        else:
            i, j = move
            new_go.board[i][j] = current_piece
            new_go.remove_died_pieces(3 - current_piece)  # 先提对方棋子
            new_go.remove_died_pieces(current_piece)      # 再检查己方
            
        new_go.n_move += 1
        new_go.X_move = not new_go.X_move  # 切换玩家状态
        return new_go

    def is_terminal(self, go):
        """判断终局条件"""
        current_player = 1 if go.X_move else 2
        return go.game_end(current_player, "MOVE")


    def evaluate(self, go):
        """胜负评估"""
        current_piece = 1 if go.X_move else 2
        score_diff = go.score(1) - (go.score(2))-2.5
        return 1 if (score_diff > 0 and current_piece == 1) or (score_diff < 0 and current_piece == 2) else 0

    def best_child(self, node):
        """增强鲁棒性的UCT计算"""
        log_n = math.log(node.visits)
        
        def safe_uct(child):
            # 处理未探索节点
            if child.visits < 1e-5:
                return float('inf')  # 优先选择未探索节点
            
            # 计算exploit部分
            exploit = child.wins / child.visits
            
            # 计算explore部分
            explore = self.c * math.sqrt(log_n / child.visits)
            
            # 计算RAVE部分
            rave_wins = self.rave_table[child.move]['wins']
            rave_visits = self.rave_table[child.move]['visits']
            rave = rave_wins / rave_visits if rave_visits > 0 else 0
            
            return exploit + explore + 0.5 * rave
        
        return max(node.children, key=safe_uct, default=None)

    def expand(self, node):
        """带初始化的节点扩展"""
        legal_moves = self.get_legal_moves(node.go_state)
        for move in legal_moves:
            new_go = self.apply_move(node.go_state, move)
            # 初始化子节点时设置最小访问次数
            child = MCTSNode(new_go, parent=node, move=move)
            child.visits = 1e-10  # 确保初始值安全
            node.children.append(child)
        return random.choice(node.children) if node.children else node

    def choose_best_move(self, node):
        """根据访问次数选择最优移动"""
        return max(node.children, key=lambda c: c.visits).move

# ------------------ 主程序接口 ------------------
if __name__ == "__main__":
    from read import readInput
    from write import writeOutput

    N = 5
    piece_type, prev_board, board = readInput(N)
    go = GO(N)
    go.set_board(piece_type, prev_board, board)
    go.X_move = (piece_type == 1)  # 初始化玩家状态
    
    mcts = OptimizedMCTS(iterations=200, timeout=9)
    action = mcts.get_input(go, piece_type)
    writeOutput(action)
