import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import os
import tensorflow as tf

MODEL_PATH = os.path.join("models", "gesture_model_v2.h5")
IMG_SIZE = (128, 128)
CLASSES = {
    0: "Gesture 1",
    1: "Gesture 2",
    2: "Gesture 3",
    3: "Gesture 4",
    4: "Gesture 5",
}


class GestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture Recognition (CNN)")
        self.root.geometry("800x500")
        self.root.resizable(False, False)

        self.model = self.load_model()

        # Main frame
        main_frame = tk.Frame(root, padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left part (Image)
        left_frame = tk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.img_label = tk.Label(
            left_frame, text="No image selected", bg="#e0e0e0")
        self.img_label.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        btn_load = tk.Button(left_frame, text="Load Image", command=self.upload_image,
                             bg="#4CAF50", fg="white", font=("Arial", 12, "bold"))
        btn_load.pack(fill=tk.X)

        # Right part (Results)
        right_frame = tk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH,
                         expand=True, padx=(20, 0))

        tk.Label(right_frame, text="Prediction:",
                 font=("Arial", 14)).pack(anchor="w")

        self.result_label = tk.Label(
            right_frame, text="...", font=("Arial", 24, "bold"), fg="#333")
        self.result_label.pack(pady=10, anchor="w")

        tk.Label(right_frame, text="Model Confidence:", font=(
            "Arial", 12)).pack(anchor="w", pady=(20, 10))

        # Frame for progress bars
        self.probs_frame = tk.Frame(right_frame)
        self.probs_frame.pack(fill=tk.X)

        self.bars = []
        self.labels = []

        # Creating frames for each class
        for i in range(len(CLASSES)):
            row = tk.Frame(self.probs_frame)
            row.pack(fill=tk.X, pady=2)

            lbl = tk.Label(row, text=f"{CLASSES[i]}: 0%", width=15, anchor="w")
            lbl.pack(side=tk.LEFT)
            self.labels.append(lbl)

            bar = ttk.Progressbar(row, length=200, mode='determinate')
            bar.pack(side=tk.LEFT, padx=5)
            self.bars.append(bar)

    def load_model(self):
        try:
            print("Loading model...")
            model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully!")
            return model
        except Exception as e:
            messagebox.showerror(
                "Error", f"Failed to load model:\n{e}")
            return None

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
        if file_path:
            self.display_image(file_path)
            self.predict(file_path)

    def display_image(self, path):
        img = Image.open(path)
        img.thumbnail((350, 350))  # resizing to fit the label
        self.tk_image = ImageTk.PhotoImage(img)
        self.img_label.config(image=self.tk_image, text="", bg="white")

    def predict(self, path):
        if self.model is None:
            return

        try:
            # 1. Preprocessing
            img = Image.open(path).convert("RGB")
            img = img.resize(IMG_SIZE)
            img_array = np.array(img).reshape(1, *IMG_SIZE, 3)
            img_array = img_array.astype('float32') / 255.0

            # 2. Prediction
            prediction = self.model.predict(img_array)[0]
            class_index = np.argmax(prediction)
            confidence = prediction[class_index]

            # 3. Updating the interface
            result_text = CLASSES.get(class_index, f"Class {class_index}")
            self.result_label.config(
                text=f"{result_text} ({confidence*100:.1f}%)")

            if confidence > 0.8:
                self.result_label.config(fg="green")
            else:
                self.result_label.config(fg="orange")

            # Updating progress bars
            for i, prob in enumerate(prediction):
                if i < len(self.bars):
                    percent = prob * 100
                    self.bars[i]['value'] = percent
                    self.labels[i].config(
                        text=f"{CLASSES.get(i, str(i))}: {percent:.1f}%")

        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = GestureApp(root)
    root.mainloop()
