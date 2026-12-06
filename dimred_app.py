# -*- coding: utf-8 -*-
"""
DimRed Explorer - приложение для исследования эффективности методов снижения
размерности при визуализации и анализе многомерных данных.

Возможности:
  * загрузка встроенных наборов данных или собственного CSV-файла;
  * снижение размерности до двух измерений семью методами
    (PCA, Kernel PCA, MDS, Isomap, LLE, t-SNE, UMAP);
  * пошаговый расчёт метода главных компонент собственной реализацией
    (ковариационная матрица + метод вращений Якоби);
  * расчёт метрик качества вложения (доверие, непрерывность, точность k-NN,
    коэффициент силуэта, корреляция расстояний) и сравнение всех методов.

Зависимости: numpy, scipy, scikit-learn, matplotlib, umap-learn (необязательно).
Запуск: python dimred_app.py
"""

import csv
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform
from sklearn import datasets
from sklearn.decomposition import KernelPCA
from sklearn.manifold import MDS, Isomap, LocallyLinearEmbedding, TSNE
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import umap

    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

SEED = 42
METHODS = ["PCA", "Kernel PCA", "MDS", "Isomap", "LLE", "t-SNE", "UMAP"]
DATASETS = [
    "Контрольный пример (Smith, 2002)",
    "Ирисы Фишера (Iris)",
    "Вина (Wine)",
    "Рак молочной железы (Breast Cancer)",
    "Рукописные цифры (Digits)",
    "Швейцарский рулет (Swiss Roll)",
]
COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
    "#7f7f7f",
    "#8c564b",
]


# ----------------------------------------------------------------------------
# Загрузка и подготовка данных
# ----------------------------------------------------------------------------
def load_builtin(name):
    """Возвращает матрицу признаков X, метки y и подпись набора."""
    if name.startswith("Контрольный"):
        x = [2.5, 0.5, 2.2, 1.9, 3.1, 2.3, 2.0, 1.0, 1.5, 1.1]
        y = [2.4, 0.7, 2.9, 2.2, 3.0, 2.7, 1.6, 1.1, 1.6, 0.9]
        return np.column_stack([x, y]), np.zeros(10, dtype=int)
    if "Iris" in name:
        d = datasets.load_iris()
    elif "Wine" in name:
        d = datasets.load_wine()
    elif "Cancer" in name:
        d = datasets.load_breast_cancer()
    elif "Digits" in name:
        d = datasets.load_digits()
    else:
        X, t = datasets.make_swiss_roll(
            n_samples=1500, noise=0.05, random_state=SEED
        )
        y = np.digitize(t, np.linspace(t.min(), t.max(), 6)[1:-1])
        return X, y
    return d.data.astype(float), d.target


def load_csv(path):
    """Читает CSV: числовые столбцы - признаки, нечисловой - метка класса."""
    with open(path, encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        rows = list(csv.reader(f, dialect))
    if len(rows) < 3:
        raise ValueError("Файл содержит меньше двух строк данных")
    header, body = rows[0], rows[1:]
    numeric_cols, label_col = [], None
    for j in range(len(header)):
        try:
            [float(r[j].replace(",", ".")) for r in body]
            numeric_cols.append(j)
        except (ValueError, IndexError):
            label_col = j
    if len(numeric_cols) < 2:
        raise ValueError(
            "Для снижения размерности нужно не менее двух числовых столбцов"
        )
    X = np.array(
        [[float(r[j].replace(",", ".")) for j in numeric_cols] for r in body]
    )
    if label_col is None:
        y = np.zeros(len(X), dtype=int)
    else:
        _, y = np.unique([r[label_col] for r in body], return_inverse=True)
    return X, y


def standardize(X):
    """Приводит каждый признак к нулевому среднему и единичной дисперсии."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0  # постоянные признаки не масштабируются
    return (X - mu) / sd


# ----------------------------------------------------------------------------
# Собственная реализация метода главных компонент
# ----------------------------------------------------------------------------
def jacobi_eigen(A, eps=1e-12, max_sweeps=100):
    """Собственные значения и векторы симметричной матрицы (метод Якоби)."""
    A = A.astype(float).copy()
    n = A.shape[0]
    V = np.eye(n)
    for _ in range(max_sweeps):
        off = np.sqrt(np.sum(A**2) - np.sum(np.diag(A) ** 2))
        if off < eps:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(A[p, q]) < eps:
                    continue
                theta = (A[q, q] - A[p, p]) / (2.0 * A[p, q])
                t = np.sign(theta) / (abs(theta) + np.sqrt(theta**2 + 1.0))
                if theta == 0:
                    t = 1.0
                c = 1.0 / np.sqrt(t**2 + 1.0)
                s = t * c
                R = np.eye(n)
                R[p, p] = R[q, q] = c
                R[p, q], R[q, p] = s, -s
                A = R.T @ A @ R
                V = V @ R
    return np.diag(A).copy(), V


def pca_manual(X, k=2):
    """Пошаговый PCA: центрирование, ковариация, собственные векторы, проекции."""
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = Xc.T @ Xc / (X.shape[0] - 1)
    vals, vecs = jacobi_eigen(cov)
    order = np.argsort(vals)[::-1]  # по убыванию дисперсии
    vals, vecs = vals[order], vecs[:, order]
    for j in range(vecs.shape[1]):  # знак: наибольшая компонента > 0
        if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
            vecs[:, j] = -vecs[:, j]
    Y = Xc @ vecs[:, :k]
    return {
        "mean": mean,
        "cov": cov,
        "eigvals": vals,
        "eigvecs": vecs,
        "evr": vals / vals.sum(),
        "Y": Y,
    }


# ----------------------------------------------------------------------------
# Методы снижения размерности и метрики качества
# ----------------------------------------------------------------------------
def reduce_data(X, method, params):
    """Снижает размерность X до 2 выбранным методом; возвращает (Y, время, с)."""
    t0 = time.perf_counter()
    nn = min(int(params["n_neighbors"]), X.shape[0] - 1)
    if method == "PCA":
        Y = pca_manual(X, 2)["Y"]
    elif method == "Kernel PCA":
        g = params["gamma"] or None
        Y = KernelPCA(n_components=2, kernel="rbf", gamma=g).fit_transform(X)
    elif method == "MDS":
        Y = MDS(
            n_components=2, n_init=1, random_state=SEED, init="classical_mds"
        ).fit_transform(X)
    elif method == "Isomap":
        Y = Isomap(n_components=2, n_neighbors=nn).fit_transform(X)
    elif method == "LLE":
        Y = LocallyLinearEmbedding(
            n_components=2,
            n_neighbors=nn,
            random_state=SEED,
            eigen_solver="dense",
        ).fit_transform(X)
    elif method == "t-SNE":
        perp = min(float(params["perplexity"]), (X.shape[0] - 1) / 3)
        Y = TSNE(
            n_components=2,
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=SEED,
        ).fit_transform(X)
    elif method == "UMAP":
        if not HAS_UMAP:
            raise RuntimeError(
                "Пакет umap-learn не установлен (pip install umap-learn)"
            )
        Y = umap.UMAP(
            n_components=2,
            n_neighbors=nn,
            min_dist=float(params["min_dist"]),
            random_state=SEED,
        ).fit_transform(X)
    else:
        raise ValueError(method)
    return Y, time.perf_counter() - t0


def neighbour_ranks(D):
    """Матрица рангов: R[i, j] - номер объекта j в списке соседей объекта i."""
    order = np.argsort(D, axis=1)
    R = np.empty_like(order)
    n = D.shape[0]
    R[np.arange(n)[:, None], order] = np.arange(n)[None, :]
    return R


def trustworthiness_manual(X, Y, k=10):
    """Доверие T(k) по Венне и Каски: штраф за «чужих» соседей во вложении."""
    n = X.shape[0]
    Dx, Dy = squareform(pdist(X)), squareform(pdist(Y))
    np.fill_diagonal(Dx, np.inf)
    np.fill_diagonal(Dy, np.inf)
    Rx = neighbour_ranks(Dx) + 1  # ранги в исходном пространстве
    nn_y = np.argsort(Dy, axis=1)[:, :k]  # k соседей во вложении
    penalty = 0.0
    for i in range(n):
        r = Rx[i, nn_y[i]]
        penalty += np.sum(np.maximum(r - k, 0))
    return 1.0 - 2.0 / (n * k * (2 * n - 3 * k - 1)) * penalty


def compute_metrics(X, Y, y, k=10):
    """Словарь метрик качества вложения Y исходных данных X с метками y."""
    k = min(k, max(1, (X.shape[0] - 1) // 3))
    m = {
        "Доверие T(k)": trustworthiness_manual(X, Y, k),
        "Непрерывность C(k)": trustworthiness_manual(Y, X, k),
    }
    classes = np.unique(y)
    if len(classes) > 1 and np.min(np.bincount(y)) >= 5:
        m["Точность k-NN (2D)"] = cross_val_score(
            KNeighborsClassifier(5), Y, y, cv=5
        ).mean()
        m["Точность k-NN (исх.)"] = cross_val_score(
            KNeighborsClassifier(5), X, y, cv=5
        ).mean()
        m["Коэф. силуэта"] = silhouette_score(Y, y)
    idx = np.random.default_rng(SEED).choice(
        len(X), min(1000, len(X)), replace=False
    )
    m["Корреляция расстояний ρ"] = spearmanr(
        pdist(X[idx]), pdist(Y[idx])
    ).statistic
    return m


# ----------------------------------------------------------------------------
# Графический интерфейс
# ----------------------------------------------------------------------------
class App(tk.Tk):
    """Главное окно приложения."""

    def __init__(self):
        super().__init__()
        self.title("DimRed Explorer - исследование методов снижения размерности")
        self.geometry("1200x800")
        self.minsize(1000, 640)
        self.X = self.y = self.Y = None
        self.metrics = {}
        self.build_ui()
        self.on_dataset_change()

    # ---------- построение интерфейса ----------
    def build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TLabelframe.Label", font=("DejaVu Sans", 10, "bold"))
        style.configure("Accent.TButton", font=("DejaVu Sans", 10, "bold"))

        self.status = tk.StringVar(value="Готово")
        ttk.Label(
            self,
            textvariable=self.status,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 2),
        ).pack(side=tk.BOTTOM, fill=tk.X)

        left = ttk.Frame(self, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        box = ttk.LabelFrame(left, text="1. Данные", padding=8)
        box.pack(fill=tk.X)
        self.ds_var = tk.StringVar(value=DATASETS[1])
        cb = ttk.Combobox(
            box,
            textvariable=self.ds_var,
            values=DATASETS,
            state="readonly",
            width=34,
        )
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_dataset_change())
        ttk.Button(box, text="Загрузить CSV…", command=self.on_load_csv).pack(
            fill=tk.X, pady=(6, 0)
        )
        self.std_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            box, text="Стандартизировать признаки", variable=self.std_var
        ).pack(anchor=tk.W, pady=(6, 0))
        self.info_var = tk.StringVar()
        ttk.Label(
            box,
            textvariable=self.info_var,
            foreground="#555555",
            wraplength=260,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(6, 0))

        box = ttk.LabelFrame(left, text="2. Метод", padding=8)
        box.pack(fill=tk.X, pady=8)
        self.method_var = tk.StringVar(value="PCA")
        for m in METHODS:
            ttk.Radiobutton(
                box,
                text=m,
                value=m,
                variable=self.method_var,
                command=self.on_method_change,
            ).pack(anchor=tk.W)

        box = ttk.LabelFrame(left, text="3. Параметры", padding=8)
        box.pack(fill=tk.X)
        self.params = {
            "n_neighbors": tk.StringVar(value="15"),
            "perplexity": tk.StringVar(value="30"),
            "min_dist": tk.StringVar(value="0.1"),
            "gamma": tk.StringVar(value=""),
        }
        labels = {
            "n_neighbors": "Число соседей k",
            "perplexity": "Perplexity (t-SNE)",
            "min_dist": "min_dist (UMAP)",
            "gamma": "γ ядра (Kernel PCA)",
        }
        self.param_widgets = {}
        for i, (key, var) in enumerate(self.params.items()):
            lab = ttk.Label(box, text=labels[key])
            ent = ttk.Entry(box, textvariable=var, width=8)
            lab.grid(row=i, column=0, sticky=tk.W, pady=2)
            ent.grid(row=i, column=1, sticky=tk.E, pady=2, padx=(8, 0))
            self.param_widgets[key] = (lab, ent)

        ttk.Button(
            left, text="▶  Выполнить", style="Accent.TButton", command=self.on_run
        ).pack(fill=tk.X, pady=(12, 4), ipady=4)
        ttk.Button(
            left, text="Сравнить все методы", command=self.on_compare
        ).pack(fill=tk.X, pady=4)
        ttk.Button(
            left, text="Сохранить рисунок…", command=self.on_save_figure
        ).pack(fill=tk.X, pady=4)
        ttk.Button(
            left, text="Экспорт координат (CSV)…", command=self.on_export
        ).pack(fill=tk.X, pady=4)

        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)

        tab_plot = ttk.Frame(self.tabs)
        self.fig = Figure(figsize=(7, 5.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab_plot)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.tabs.add(tab_plot, text="Визуализация")

        tab_metrics = ttk.Frame(self.tabs, padding=10)
        self.tree = ttk.Treeview(
            tab_metrics,
            columns=("metric", "value", "hint"),
            show="headings",
            height=12,
        )
        for col, title, w in [
            ("metric", "Показатель", 220),
            ("value", "Значение", 110),
            ("hint", "Интерпретация", 480),
        ]:
            self.tree.heading(col, text=title)
            self.tree.column(
                col, width=w, anchor=tk.W if col != "value" else tk.CENTER
            )
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tabs.add(tab_metrics, text="Метрики качества")

        tab_pca = ttk.Frame(self.tabs, padding=10)
        self.pca_text = tk.Text(
            tab_pca, font=("DejaVu Sans Mono", 10), wrap=tk.NONE
        )
        self.pca_text.pack(fill=tk.BOTH, expand=True)
        self.tabs.add(tab_pca, text="Расчёт PCA по шагам")

        self.on_method_change()

    # ---------- обработчики событий ----------
    def on_dataset_change(self):
        """Загружает выбранный встроенный набор данных."""
        name = self.ds_var.get()
        self.X, self.y = load_builtin(name)
        if name.startswith("Контрольный"):
            self.std_var.set(False)  # в примере данные только центрируются
        self.show_info(name)

    def on_load_csv(self):
        """Загружает пользовательский набор данных из CSV-файла."""
        path = filedialog.askopenfilename(
            filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")]
        )
        if not path:
            return
        try:
            self.X, self.y = load_csv(path)
        except Exception as err:
            messagebox.showerror("Ошибка загрузки", str(err))
            return
        self.ds_var.set(path.split("/")[-1])
        self.show_info(self.ds_var.get())

    def show_info(self, name):
        n, d = self.X.shape
        self.info_var.set(
            f"Объектов: {n}\nПризнаков: {d}\nКлассов: {len(np.unique(self.y))}"
        )
        self.status.set(f"Загружен набор «{name}»")

    def on_method_change(self):
        """Делает активными только параметры выбранного метода."""
        used = {
            "PCA": [],
            "MDS": [],
            "Kernel PCA": ["gamma"],
            "Isomap": ["n_neighbors"],
            "LLE": ["n_neighbors"],
            "t-SNE": ["perplexity"],
            "UMAP": ["n_neighbors", "min_dist"],
        }[self.method_var.get()]
        for key, (lab, ent) in self.param_widgets.items():
            ent.configure(state=tk.NORMAL if key in used else tk.DISABLED)

    def read_params(self):
        """Проверяет и возвращает значения параметров."""
        p = {}
        try:
            p["n_neighbors"] = int(self.params["n_neighbors"].get())
            p["perplexity"] = float(self.params["perplexity"].get())
            p["min_dist"] = float(self.params["min_dist"].get())
            g = self.params["gamma"].get().strip()
            p["gamma"] = float(g) if g else 0.0
        except ValueError:
            raise ValueError("Параметры должны быть числами")
        if (
            p["n_neighbors"] < 2
            or p["perplexity"] <= 0
            or not 0 <= p["min_dist"] <= 1
        ):
            raise ValueError(
                "Недопустимые значения: k ≥ 2, perplexity > 0, 0 ≤ min_dist ≤ 1"
            )
        return p

    def prepared_X(self):
        return standardize(self.X) if self.std_var.get() else self.X

    def on_run(self):
        """Снижает размерность выбранным методом и выводит результаты."""
        try:
            params = self.read_params()
            X = self.prepared_X()
            method = self.method_var.get()
            self.status.set(f"Выполняется {method}…")
            self.update_idletasks()
            self.Y, sec = reduce_data(X, method, params)
            self.metrics = compute_metrics(X, self.Y, self.y)
        except Exception as err:
            messagebox.showerror("Ошибка", str(err))
            self.status.set("Ошибка выполнения")
            return
        self.draw_embedding(self.ax, self.Y, f"{method}: {self.ds_var.get()}")
        self.canvas.draw()
        self.fill_metrics(sec)
        self.show_pca_report(X)
        self.status.set(
            f"{method} выполнен за {sec:.3f} с; "
            f"T = {self.metrics['Доверие T(k)']:.3f}"
        )

    def draw_embedding(self, ax, Y, title):
        """Рисует диаграмму рассеяния вложения с раскраской по классам."""
        ax.clear()
        classes = np.unique(self.y)
        for c in classes:
            sel = self.y == c
            ax.scatter(
                Y[sel, 0],
                Y[sel, 1],
                s=14 if len(Y) > 50 else 50,
                color=COLORS[c % len(COLORS)],
                edgecolor="white",
                linewidth=0.4,
                label=f"класс {c}" if len(classes) > 1 else None,
            )
        if 1 < len(classes) <= 10:
            ax.legend(frameon=False, fontsize=8, markerscale=1.5, loc="best")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Компонента 1")
        ax.set_ylabel("Компонента 2")
        ax.grid(alpha=0.3)

    def fill_metrics(self, sec):
        """Заполняет таблицу метрик качества."""
        hints = {
            "Доверие T(k)": "1 - во вложении нет «ложных» соседей",
            "Непрерывность C(k)": "1 - исходные соседи не разорваны",
            "Точность k-NN (2D)": "Разделимость классов на плоскости",
            "Точность k-NN (исх.)": "Та же точность в исходном пространстве",
            "Коэф. силуэта": "От -1 до 1; выше - компактнее классы",
            "Корреляция расстояний ρ": "Сохранение глобальной структуры",
        }
        self.tree.delete(*self.tree.get_children())
        for k, v in self.metrics.items():
            self.tree.insert("", tk.END, values=(k, f"{v:.4f}", hints.get(k, "")))
        self.tree.insert(
            "",
            tk.END,
            values=("Время работы, с", f"{sec:.3f}", "Зависит от компьютера"),
        )

    def show_pca_report(self, X):
        """Выводит промежуточные результаты собственной реализации PCA."""
        r = pca_manual(X, min(2, X.shape[1]))
        np.set_printoptions(precision=9, suppress=True, linewidth=140)
        lines = [
            "ШАГ 1. Средние значения признаков:",
            str(r["mean"]),
            "",
            "ШАГ 2. Ковариационная матрица:",
            str(r["cov"]),
            "",
            "ШАГ 3. Собственные значения (метод Якоби, по убыванию):",
            str(r["eigvals"]),
            "",
            "ШАГ 4. Собственные векторы (по столбцам):",
            str(r["eigvecs"]),
            "",
            "Доля объяснённой дисперсии:",
            str(np.round(r["evr"], 6)),
            "",
            "ШАГ 5. Координаты объектов в пространстве главных компонент:",
        ]
        n_show = min(len(r["Y"]), 20)
        for i in range(n_show):
            lines.append(
                f"{i + 1:4d}  " + "  ".join(f"{v:14.9f}" for v in r["Y"][i])
            )
        if len(r["Y"]) > n_show:
            lines.append(f"… ещё {len(r['Y']) - n_show} строк")
        self.pca_text.delete("1.0", tk.END)
        self.pca_text.insert("1.0", "\n".join(lines))

    def on_compare(self):
        """Применяет все методы к текущему набору; сводка в новом окне."""
        try:
            params = self.read_params()
        except ValueError as err:
            messagebox.showerror("Ошибка", str(err))
            return
        X = self.prepared_X()
        win = tk.Toplevel(self)
        win.title("Сравнение методов: " + self.ds_var.get())
        win.geometry("1180x800")
        fig = Figure(figsize=(11.5, 5.4), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        cols = ("method", "T", "C", "knn", "sil", "rho", "time")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=8)
        for c, t in zip(
            cols, ["Метод", "T(k)", "C(k)", "k-NN", "Силуэт", "ρ", "Время, с"]
        ):
            tree.heading(c, text=t)
            tree.column(c, width=140, anchor=tk.CENTER)
        tree.pack(fill=tk.X, padx=10, pady=10)
        for i, m in enumerate(METHODS):
            self.status.set(f"Сравнение: {m}…")
            self.update()
            try:
                Y, sec = reduce_data(X, m, params)
                met = compute_metrics(X, Y, self.y)
            except Exception as err:
                tree.insert(
                    "",
                    tk.END,
                    values=(m, "ошибка", str(err)[:40], "", "", "", ""),
                )
                continue
            ax = fig.add_subplot(2, 4, i + 1)
            self.draw_embedding(ax, Y, m)
            ax.legend().remove() if ax.get_legend() else None
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            g = lambda k: f"{met[k]:.3f}" if k in met else "-"
            tree.insert(
                "",
                tk.END,
                values=(
                    m,
                    g("Доверие T(k)"),
                    g("Непрерывность C(k)"),
                    g("Точность k-NN (2D)"),
                    g("Коэф. силуэта"),
                    g("Корреляция расстояний ρ"),
                    f"{sec:.3f}",
                ),
            )
        fig.tight_layout()
        canvas.draw()
        self.status.set("Сравнение завершено")

    def on_save_figure(self):
        """Сохраняет текущую диаграмму в файл PNG."""
        if self.Y is None:
            messagebox.showwarning(
                "Нет результата", "Сначала выполните снижение размерности"
            )
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")]
        )
        if path:
            self.fig.savefig(path, dpi=200, bbox_inches="tight")
            self.status.set(f"Рисунок сохранён: {path}")

    def on_export(self):
        """Сохраняет координаты двумерного вложения и метки классов в CSV."""
        if self.Y is None:
            messagebox.showwarning(
                "Нет результата", "Сначала выполните снижение размерности"
            )
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if path:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["component_1", "component_2", "label"])
                for (a, b), c in zip(self.Y, self.y):
                    w.writerow([f"{a:.6f}", f"{b:.6f}", int(c)])
            self.status.set(f"Координаты сохранены: {path}")


def main():
    """Тело программы: создание главного окна и запуск цикла обработки событий."""
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
