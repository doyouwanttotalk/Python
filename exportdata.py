import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QVBoxLayout, 
                             QHBoxLayout, QWidget, QFileDialog, QTextEdit, QLabel, QCheckBox)
from PyQt5.QtCore import Qt

class TransformationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Coordinate Transformation & Full Data Export Tool")
        self.setGeometry(100, 100, 1400, 950)

    # 数据存储
        self.points_A_raw = None      # 原始 A 组
        self.points_B_raw = None      # 原始 B 组
        self.points_index_raw = None  # 原始 Index
        
        # 累加后的结果存储（用于导出）
        self.all_A_trans = None
        self.all_B_target = None
        self.all_errors = None
        self.all_indices = None
        self.all_y_coords = None
        
        self.datasets_cnt = 0   
        self.yaxis_flip = 0

        self.initUI()

    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # --- 左侧控制面板 ---
        control_panel = QVBoxLayout()
        
        control_panel.addWidget(QLabel("<b>Data Operations</b>"))
        self.btn_load_a = QPushButton("1. Load Dataset A (Standard)")
        self.btn_load_a.clicked.connect(lambda: self.load_points('A'))
        control_panel.addWidget(self.btn_load_a)
        
        self.btn_load_b = QPushButton("2. Load Dataset B (Flip/Angle)")
        self.btn_load_b.clicked.connect(lambda: self.load_points('B'))
        control_panel.addWidget(self.btn_load_b)
        
        self.btn_calculate = QPushButton("3. Run Transform & Analyze")
        self.btn_calculate.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; height: 40px;")
        self.btn_calculate.clicked.connect(self.run_transformation)
        control_panel.addWidget(self.btn_calculate)

        # 导出按钮
        self.btn_export = QPushButton("4. Export Full Data to Excel")
        self.btn_export.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; height: 40px;")
        self.btn_export.clicked.connect(self.export_to_excel)
        control_panel.addWidget(self.btn_export)

        control_panel.addSpacing(20)
        control_panel.addWidget(QLabel("<b>Visibility Control</b>"))
        self.cb_x = QCheckBox("Show X-Error")
        self.cb_y = QCheckBox("Show Y-Error")
        self.cb_z = QCheckBox("Show Z-Error")
        for cb in [self.cb_x, self.cb_y, self.cb_z]:
            cb.setChecked(True)
            cb.stateChanged.connect(self.update_plots_only)
            control_panel.addWidget(cb)

        control_panel.addSpacing(20)
        self.result_log = QTextEdit()
        self.result_log.setReadOnly(True)
        control_panel.addWidget(self.result_log)
        
        # --- 右侧绘图区域 ---
        self.figure = plt.figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        
        layout.addLayout(control_panel, 1)
        layout.addWidget(self.canvas, 4)

    def load_points(self, target):
        path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "Data Files (*.txt *.csv)")
        if path:
            try:
                data = np.loadtxt(path)
                self.points_B_raw = data[:, [0,1,2]]
                self.points_A_raw = data[:, [3,4,5]]
                self.points_index_raw = data[:, 6]
                self.yaxis_flip = 0 if target == 'A' else 1
                self.result_log.append(f"-> Data loaded: {len(data)} pts (Mode: {'Standard' if target=='A' else 'Flip'})")
            except Exception as e:
                self.result_log.append(f"Load Error: {str(e)}")

    def estimate_rigid_transform(self, A, B):
        centroid_A = np.mean(A, axis=0)
        centroid_B = np.mean(B, axis=0)
        H = (A - centroid_A).T @ (B - centroid_B)
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[2, :] *= -1
            R = Vt.T @ U.T
        t = centroid_B - R @ centroid_A
        return R, t

    def run_transformation(self):
        if self.points_A_raw is None:
            return
        
        # 计算转换
        R, t = self.estimate_rigid_transform(self.points_A_raw, self.points_B_raw)
        A_trans = (R @ self.points_A_raw.T).T + t
        errors = A_trans - self.points_B_raw
        
        # 累加数据用于导出和绘图
        if self.datasets_cnt == 0:
            self.all_A_trans = A_trans
            self.all_B_target = self.points_B_raw
            self.all_errors = errors
            self.all_indices = self.points_index_raw
            self.all_y_coords = self.points_B_raw[:, 1]
            self.datasets_cnt = 1
        else:
            self.all_A_trans = np.vstack((self.all_A_trans, A_trans))
            self.all_B_target = np.vstack((self.all_B_target, self.points_B_raw))
            self.all_errors = np.vstack((self.all_errors, errors))
            self.all_indices = np.concatenate((self.all_indices, self.points_index_raw))
            self.all_y_coords = np.concatenate((self.all_y_coords, self.points_B_raw[:, 1]))

        self.result_log.append(f"RMS Error: {np.sqrt(np.mean(np.square(errors))):.6f}")
        self.update_plots_only()

    def export_to_excel(self):
        if self.all_errors is None:
            self.result_log.append("No data to export!")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save Excel", "transformed_data.xlsx", "Excel Files (*.xlsx)")
        if path:
            try:
                # 构造导出表格
                df_data = {
                    'Index': self.all_indices,
                    'A_Trans_X': self.all_A_trans[:, 0],
                    'A_Trans_Y': self.all_A_trans[:, 1],
                    'A_Trans_Z': self.all_A_trans[:, 2],
                    'B_Target_X': self.all_B_target[:, 0],
                    'B_Target_Y': self.all_B_target[:, 1],
                    'B_Target_Z': self.all_B_target[:, 2],
                    'Err_X_mm': self.all_errors[:, 0],
                    'Err_Y_mm': self.all_errors[:, 1],
                    'Err_Z_mm': self.all_errors[:, 2]
                }
                
                if self.yaxis_flip != 0:
                    df_data['Err_X_deg'] = np.degrees(np.arctan(self.all_errors[:, 0] / self.all_y_coords))
                    df_data['Err_Z_deg'] = np.degrees(np.arctan(self.all_errors[:, 2] / self.all_y_coords))

                #df = pd.DataFrame(df_data).sort_values(by=['B_Target_Y'])
                df = pd.DataFrame(df_data)
                df.to_excel(path, index=False)
                self.result_log.append(f"Successfully exported to: {path}")
            except Exception as e:
                self.result_log.append(f"Export Error: {str(e)}")

    def update_plots_only(self):
        if self.all_A_trans is None: return
        self.figure.clear()
        
        # 3D Plot - Aligned
        ax2 = self.figure.add_subplot(211, projection='3d')
        ax2.scatter(self.all_A_trans[:,0], self.all_A_trans[:,1], self.all_A_trans[:,2], c='g', s=5, label='A_Aligned')
        ax2.scatter(self.all_B_target[:,0], self.all_B_target[:,1], self.all_B_target[:,2], c='b', s=2, alpha=0.3, label='B_Target')
        ax2.set_title("Unified Coordinate System")
        ax2.legend()

        # 2D Error Plot
        ax3 = self.figure.add_subplot(212)
        x_axis = self.all_y_coords if self.yaxis_flip == 0 else self.all_indices
        
        configs = [(self.cb_x, 0, 'r', 'X'), (self.cb_y, 1, 'g', 'Y'), (self.cb_z, 2, 'b', 'Z')]
        for cb, idx, color, lbl in configs:
            if cb.isChecked():
                y_vals = self.all_errors[:, idx]
                if self.yaxis_flip != 0 and idx != 1:
                    y_vals = np.degrees(np.arctan(y_vals / self.all_y_coords))
                ax3.scatter(x_axis, y_vals, c=color, s=15, alpha=0.6, label=f"{lbl} Error")

        ax3.axhline(0, color='black', lw=1)
        ax3.set_xlabel("Y-Coord or Index")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        self.canvas.draw()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TransformationApp()
    window.show()
    sys.exit(app.exec_())