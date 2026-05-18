import os
import tkinter as tk
from tkinter import messagebox

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageTk

from predict import load_payload, predict_char
from preprocess import preprocess_canvas_bgr_to_mnist28


MNIST_MODEL_PATH = os.path.join("models", "svm_hog.joblib")
EMNIST_MODEL_PATH = os.path.join("models", "emnist_balanced_svm_hog.joblib")


class HandwritingGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Handwriting Recognizer (HOG + SVM)")

        # ====== 可调参数 ======
        self.canvas_size = 560
        self.bg = "white"
        self.fg = "black"

        # 画笔大小（滑条会控制它）
        self.brush_var = tk.IntVar(value=35)

        # 预览显示倍数（28x28 放大显示）
        self.preview_scale = 8  # 28*8=224px 预览图大小

        # ====== 内存画布（PIL） ======
        self.image = Image.new("RGB", (self.canvas_size, self.canvas_size), self.bg)
        self.draw = ImageDraw.Draw(self.image)

        # ====== 布局：左侧画板 + 右侧控制/预览 ======
        self.frame_left = tk.Frame(root)
        self.frame_left.grid(row=0, column=0, padx=10, pady=10)

        self.frame_right = tk.Frame(root)
        self.frame_right.grid(row=0, column=1, padx=10, pady=10, sticky="n")

        # ====== 画板 ======
        self.canvas = tk.Canvas(
            self.frame_left,
            width=self.canvas_size,
            height=self.canvas_size,
            bg=self.bg,
            highlightthickness=1,
            highlightbackground="#999",
        )
        self.canvas.grid(row=0, column=0)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        # ====== 右侧：模型选择 ======
        tk.Label(self.frame_right, text="模型选择 / Model", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w"
        )

        self.model_var = tk.StringVar(value="MNIST(数字0-9)")
        self.model_map = {
            "MNIST(数字0-9)": MNIST_MODEL_PATH,
            "EMNIST Balanced(47类字符)": EMNIST_MODEL_PATH,
        }
        tk.OptionMenu(self.frame_right, self.model_var, *self.model_map.keys()).grid(
            row=1, column=0, sticky="ew", pady=(2, 10)
        )

        # ====== 右侧：画笔大小滑条 ======
        tk.Label(self.frame_right, text="画笔大小 / Brush", font=("Segoe UI", 10, "bold")).grid(
            row=2, column=0, sticky="w"
        )
        self.brush_scale = tk.Scale(
            self.frame_right,
            from_=6,
            to=60,
            orient="horizontal",
            variable=self.brush_var,
            command=self.on_brush_change,
        )
        self.brush_scale.grid(row=3, column=0, sticky="ew", pady=(2, 10))

        self.brush_label = tk.Label(self.frame_right, text=f"当前画笔：{self.brush_var.get()}")
        self.brush_label.grid(row=4, column=0, sticky="w", pady=(0, 10))

        # ====== 右侧：按钮 ======
        self.btn_predict = tk.Button(self.frame_right, text="识别 / Predict", command=self.on_predict)
        self.btn_predict.grid(row=5, column=0, sticky="ew")

        self.btn_clear = tk.Button(self.frame_right, text="清空 / Clear", command=self.clear)
        self.btn_clear.grid(row=6, column=0, sticky="ew", pady=(6, 10))

        # ====== 右侧：结果 ======
        self.result_label = tk.Label(self.frame_right, text="结果：-", font=("Segoe UI", 14))
        self.result_label.grid(row=7, column=0, sticky="w", pady=(0, 12))

        # ====== 右侧：28x28 实时预览 ======
        tk.Label(self.frame_right, text="28×28 预览（模型输入）", font=("Segoe UI", 10, "bold")).grid(
            row=8, column=0, sticky="w"
        )
        self.preview_label = tk.Label(self.frame_right, bd=1, relief="solid")
        self.preview_label.grid(row=9, column=0, pady=(6, 0), sticky="w")

        # 保持 PhotoImage 引用，避免被垃圾回收
        self._preview_photo = None

        # 模型缓存
        self.payload_cache = {}

        # 首次刷新预览
        self.update_preview()

        # 让右侧控件列自适应
        self.frame_right.grid_columnconfigure(0, weight=1)

    # ====== 绘制相关 ======
    def on_brush_change(self, _=None):
        self.brush_label.config(text=f"当前画笔：{self.brush_var.get()}")

    def paint(self, event):
        x, y = event.x, event.y
        r = int(self.brush_var.get()) // 2

        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=self.fg, outline=self.fg)
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=self.fg, outline=self.fg)

        # 每次画的时候刷新预览（实时）
        self.update_preview()

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("RGB", (self.canvas_size, self.canvas_size), self.bg)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="结果：-")
        self.update_preview()

    # ====== 预览相关 ======
    def update_preview(self):
        """
        把当前画板内容走一遍 preprocess，得到 28x28，并显示在右侧。
        """
        img_rgb = np.array(self.image)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        img28 = preprocess_canvas_bgr_to_mnist28(img_bgr)  # 28x28 uint8, 黑底白字

        # 放大显示（Nearest 保持像素块效果）
        big = cv2.resize(
            img28,
            (28 * self.preview_scale, 28 * self.preview_scale),
            interpolation=cv2.INTER_NEAREST,
        )

        # 转成 PIL，再转 Tk 图像
        pil = Image.fromarray(big)  # 灰度图
        self._preview_photo = ImageTk.PhotoImage(pil)
        self.preview_label.config(image=self._preview_photo)

    # ====== 模型加载/预测 ======
    def _get_payload(self, path: str):
        if path in self.payload_cache:
            return self.payload_cache[path]
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        payload = load_payload(path)
        self.payload_cache[path] = payload
        return payload

    def on_predict(self):
        model_key = self.model_var.get()
        model_path = self.model_map[model_key]

        try:
            payload = self._get_payload(model_path)
        except FileNotFoundError:
            messagebox.showwarning(
                "模型不存在",
                f"找不到模型文件：{model_path}\n"
                f"MNIST请先运行：python src/train_mnist.py\n"
                f"EMNIST请先运行：python src/train_emnist_balanced.py",
            )
            return
        except Exception as e:
            messagebox.showerror("加载模型失败", str(e))
            return

        img_rgb = np.array(self.image)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img28 = preprocess_canvas_bgr_to_mnist28(img_bgr)

        ch = predict_char(payload, img28)
        dataset = payload.get("dataset", "unknown")
        n_cls = len(payload.get("classes", []))
        self.result_label.config(text=f"结果：{ch}   ({dataset}, {n_cls}类)")


def main():
    root = tk.Tk()
    HandwritingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()