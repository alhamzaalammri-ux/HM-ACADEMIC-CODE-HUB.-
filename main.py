# -*- coding: utf-8 -*-
"""
Hamza Alammari ML Analyzer
A beginner-friendly desktop application for comparing machine-learning classifiers.
Run: python main.py
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class HamzaAlammariMLApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hamza Alammari ML Analyzer | نظام مقارنة خوارزميات التعلم الآلي")
        self.root.geometry("1180x760")
        self.root.minsize(1000, 650)
        self.root.configure(bg="#101827")

        self.data = None
        self.target_col = None
        self.results = []
        self.current_dataset_name = "Iris"

        self._style()
        self._build_ui()
        self.load_iris_data()

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", background="#182538", foreground="#edf2f7",
                        fieldbackground="#182538", rowheight=30, font=("Arial", 10))
        style.configure("Treeview.Heading", background="#263a55", foreground="white",
                        font=("Arial", 10, "bold"))
        style.map("Treeview", background=[("selected", "#315d91")])
        style.configure("TCombobox", padding=6)

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#111d30", height=86)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="HAMZA ALAMMARI ML ANALYZER", bg="#111d30", fg="#63c5ff",
                 font=("Arial", 20, "bold")).pack(anchor="w", padx=24, pady=(13, 0))
        tk.Label(header, text="نظام مقارنة أداء خوارزميات التعلم الآلي",
                 bg="#111d30", fg="#f1f5f9", font=("Arial", 13)).pack(anchor="w", padx=26)

        controls = tk.Frame(self.root, bg="#101827")
        controls.pack(fill="x", padx=20, pady=15)

        self.dataset_label = tk.Label(controls, text="مجموعة البيانات: Iris",
                                      bg="#101827", fg="#dbeafe", font=("Arial", 11, "bold"))
        self.dataset_label.pack(side="left", padx=8)

        tk.Button(controls, text="تحميل ملف CSV", command=self.load_csv,
                  bg="#2563eb", fg="white", relief="flat", padx=14, pady=8,
                  font=("Arial", 10, "bold"), cursor="hand2").pack(side="right", padx=5)
        tk.Button(controls, text="استعادة بيانات Iris", command=self.load_iris_data,
                  bg="#334155", fg="white", relief="flat", padx=14, pady=8,
                  font=("Arial", 10), cursor="hand2").pack(side="right", padx=5)
        tk.Button(controls, text="تشغيل المقارنة", command=self.run_comparison,
                  bg="#0f9d78", fg="white", relief="flat", padx=18, pady=8,
                  font=("Arial", 10, "bold"), cursor="hand2").pack(side="right", padx=5)

        self.status = tk.Label(self.root, text="جاهز. اختر البيانات ثم اضغط تشغيل المقارنة.",
                               bg="#101827", fg="#94a3b8", font=("Arial", 10))
        self.status.pack(anchor="w", padx=28, pady=(0, 8))

        body = tk.Frame(self.root, bg="#101827")
        body.pack(fill="both", expand=True, padx=20, pady=(0, 18))

        left = tk.Frame(body, bg="#182538", highlightbackground="#2b3d55", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        right = tk.Frame(body, bg="#182538", highlightbackground="#2b3d55", highlightthickness=1)
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))

        tk.Label(left, text="نتائج المقارنة", bg="#182538", fg="#f8fafc",
                 font=("Arial", 14, "bold")).pack(anchor="w", padx=16, pady=14)

        cols = ("algorithm", "accuracy", "precision", "recall", "f1")
        self.table = ttk.Treeview(left, columns=cols, show="headings", height=9)
        headings = {"algorithm": "الخوارزمية", "accuracy": "Accuracy",
                    "precision": "Precision", "recall": "Recall", "f1": "F1-Score"}
        widths = {"algorithm": 150, "accuracy": 90, "precision": 90, "recall": 90, "f1": 90}
        for col in cols:
            self.table.heading(col, text=headings[col])
            self.table.column(col, width=widths[col], anchor="center")
        self.table.pack(fill="x", padx=14)

        self.best_label = tk.Label(left, text="أفضل نتيجة: —", bg="#182538",
                                   fg="#6ee7b7", font=("Arial", 11, "bold"))
        self.best_label.pack(anchor="w", padx=17, pady=12)

        tk.Label(left, text="شرح الخوارزميات", bg="#182538", fg="#f8fafc",
                 font=("Arial", 12, "bold")).pack(anchor="w", padx=16, pady=(8, 4))
        explanation = (
            "• KNN: يصنّف العينة حسب أقرب عينات إليها.\n"
            "• Decision Tree: يتخذ قرارات متتابعة على شكل شجرة.\n"
            "• Random Forest: يجمع عدة أشجار لتحسين التنبؤ.\n"
            "• SVM: يبحث عن أفضل حد فاصل بين الفئات.\n"
            "• Logistic Regression: يحسب احتمالات انتماء العينة للفئات."
        )
        tk.Label(left, text=explanation, justify="left", anchor="w",
                 bg="#182538", fg="#cbd5e1", font=("Arial", 10),
                 wraplength=520).pack(fill="x", padx=17, pady=7)

        tk.Label(right, text="مخطط مقارنة الدقة", bg="#182538", fg="#f8fafc",
                 font=("Arial", 14, "bold")).pack(anchor="w", padx=16, pady=14)
        self.chart_frame = tk.Frame(right, bg="#182538")
        self.chart_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        self.details = tk.Text(right, height=8, bg="#111d30", fg="#dbeafe",
                               insertbackground="white", relief="flat",
                               font=("Consolas", 10), wrap="word")
        self.details.pack(fill="x", padx=14, pady=(0, 14))
        self.details.insert("1.0", "تفاصيل التجربة ستظهر هنا بعد تشغيل المقارنة.")
        self.details.configure(state="disabled")

        footer = tk.Label(self.root, text="حمزه العماري | مشروع تعليمي لمقارنة خوارزميات التصنيف",
                          bg="#111d30", fg="#7890aa", font=("Arial", 9), pady=7)
        footer.pack(fill="x", side="bottom")

    def load_iris_data(self):
        iris = load_iris(as_frame=True)
        df = iris.frame.copy()
        df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
        df = df.drop(columns=["target"])
        self.data = df
        self.target_col = "species"
        self.current_dataset_name = "Iris"
        self.dataset_label.config(text=f"مجموعة البيانات: Iris ({len(df)} سجل)")
        self.status.config(text="تم تحميل بيانات Iris التجريبية بنجاح.")
        self._clear_results()

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            if df.shape[1] < 2 or len(df) < 10:
                raise ValueError("يجب أن يحتوي الملف على عمودين على الأقل و10 صفوف.")
            self.data = df
            self.target_col = df.columns[-1]
            self.current_dataset_name = os.path.basename(path)
            self.dataset_label.config(text=f"مجموعة البيانات: {self.current_dataset_name} | الهدف: {self.target_col}")
            self.status.config(text="تم تحميل الملف. اعتُبر العمود الأخير هو عمود التصنيف (Target).")
            self._clear_results()
        except Exception as e:
            messagebox.showerror("تعذر تحميل الملف", str(e))

    def _clear_results(self):
        for item in self.table.get_children():
            self.table.delete(item)
        self.results = []
        self.best_label.config(text="أفضل نتيجة: —")
        for child in self.chart_frame.winfo_children():
            child.destroy()
        self._set_details("تفاصيل التجربة ستظهر هنا بعد تشغيل المقارنة.")

    def _set_details(self, value):
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", value)
        self.details.configure(state="disabled")

    def run_comparison(self):
        if self.data is None:
            messagebox.showwarning("تنبيه", "حمّل البيانات أولاً.")
            return
        try:
            df = self.data.copy().dropna(subset=[self.target_col])
            X = df.drop(columns=[self.target_col])
            y = df[self.target_col].astype(str)

            # Convert categorical input columns into numeric values.
            X = pd.get_dummies(X, dummy_na=True)
            X = X.replace([np.inf, -np.inf], np.nan)
            if X.shape[1] == 0:
                raise ValueError("لا توجد أعمدة خصائص صالحة.")
            if y.nunique() < 2:
                raise ValueError("يجب أن يحتوي عمود التصنيف على فئتين على الأقل.")
            if y.value_counts().min() < 2:
                raise ValueError("كل فئة تحتاج إلى سجلين على الأقل.")

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )

            models = {
                "KNN": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     KNeighborsClassifier(n_neighbors=5)),
                "Decision Tree": make_pipeline(SimpleImputer(strategy="median"),
                                               DecisionTreeClassifier(random_state=42)),
                "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                               RandomForestClassifier(n_estimators=100, random_state=42)),
                "SVM": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     SVC(kernel="rbf")),
                "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                     LogisticRegression(max_iter=2000))
            }

            self._clear_results()
            for name, model in models.items():
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                row = {
                    "name": name,
                    "accuracy": accuracy_score(y_test, pred),
                    "precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                    "recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                    "f1": f1_score(y_test, pred, average="weighted", zero_division=0),
                    "matrix": confusion_matrix(y_test, pred).tolist()
                }
                self.results.append(row)
                self.table.insert("", "end", values=(
                    name, f"{row['accuracy']*100:.2f}%",
                    f"{row['precision']*100:.2f}%",
                    f"{row['recall']*100:.2f}%",
                    f"{row['f1']*100:.2f}%"
                ))

            best = max(self.results, key=lambda r: r["accuracy"])
            self.best_label.config(text=f"أفضل نتيجة حسب Accuracy: {best['name']} — {best['accuracy']*100:.2f}%")
            self._draw_chart()
            summary = (
                f"اسم البيانات: {self.current_dataset_name}\n"
                f"عدد السجلات المستخدمة: {len(df)}\n"
                f"عدد الخصائص بعد التجهيز: {X.shape[1]}\n"
                f"حجم بيانات التدريب: {len(X_train)} | الاختبار: {len(X_test)}\n"
                f"عمود التصنيف: {self.target_col}\n\n"
                f"أفضل خوارزمية في هذه التجربة: {best['name']}\n"
                f"Accuracy: {best['accuracy']*100:.2f}%\n"
                f"ملاحظة: النتائج تتغير حسب البيانات وتقسيم التدريب والاختبار."
            )
            self._set_details(summary)
            self.status.config(text="اكتملت المقارنة بنجاح. يمكنك مراجعة الجدول والمخطط.")
        except Exception as e:
            messagebox.showerror("خطأ أثناء التجربة", str(e))
            self.status.config(text="لم تكتمل التجربة؛ راجع رسالة الخطأ.")

    def _draw_chart(self):
        for child in self.chart_frame.winfo_children():
            child.destroy()
        names = [r["name"] for r in self.results]
        values = [r["accuracy"] * 100 for r in self.results]
        fig = Figure(figsize=(6.2, 4.0), dpi=100, facecolor="#182538")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#182538")
        bars = ax.bar(names, values, color=["#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#f472b6"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Accuracy (%)", color="#dbeafe")
        ax.set_title("Model Accuracy Comparison", color="white", pad=14)
        ax.tick_params(axis="x", rotation=18, colors="#dbeafe", labelsize=8)
        ax.tick_params(axis="y", colors="#dbeafe")
        for spine in ax.spines.values():
            spine.set_color("#52647a")
        ax.grid(axis="y", alpha=0.18, color="white")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, value + 1, f"{value:.1f}%",
                    ha="center", color="white", fontsize=8)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    root = tk.Tk()
    app = HamzaAlammariMLApp(root)
    root.mainloop()
