import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import threading
import warnings
warnings.filterwarnings("error")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

# Імпорт бекенду та фронтенду
from backend import construct_smart_cbs, get_cbs_curvature_and_torsion, get_cbs_s, get_cbs_cvi, \
    get_cbs_eod, get_cbs_cvi_by_force, get_cbs_momentum_and_force, get_cbs_eod_by_momentum
from frontend import plot_3d_cbs, plot_yz_plane
from example import example_helix, example_logarithmic, example_pancake, example_knot, example_curve_between_walls

DUMMY_POINTS_N_TO_USE_MOMENTUM_AND_FORCE = 100
CBS_COLOR = '#ff7f0e'
REAL_COLOR = '#1f77b4aa'
NODE_COLOR = '#223322aa'
MAX_TOTAL_DUMMIES = 800


class CBSSystemApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Програмне забезпечення для моделювання просторових КБС")
        self.geometry("1650x850")

        self.cancel_flag = threading.Event()
        self.calc_thread = None

        style = ttk.Style()
        style.theme_use('clam')

        # Основне розпланування
        self.left_frame = ttk.Frame(self, width=350, padding=10)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)

        self.right_frame = ttk.Frame(self, padding=10)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- ПАНЕЛЬ КЕРУВАННЯ ---
        ttk.Label(self.left_frame, text="Налаштування моделі", font=('Helvetica', 12, 'bold')).pack(pady=(0, 10))

        ttk.Label(self.left_frame, text="Задача інтерполяції:").pack(anchor=tk.W)
        self.task_var = tk.StringVar(value="Хелікс")
        self.task_cb = ttk.Combobox(self.left_frame, textvariable=self.task_var,
                                    values=["Хелікс", "Логарифмічна спіраль", "Крива Pancake", "Вузол Trefoil",
                                            "Задача Ерміта"],
                                    state="readonly")
        self.task_cb.pack(fill=tk.X, pady=(0, 10))
        self.task_cb.bind("<<ComboboxSelected>>", self.on_task_change)

        # Реєстрація команди валідації (додаємо перед створенням полів вводу)
        self.vcmd = (self.register(self._validate_float), '%P')

        # Параметри кривої (Хелікс)
        self.helix_frame = ttk.LabelFrame(self.left_frame, text="Параметри кривої", padding=5)
        self.r_var = tk.DoubleVar(value=1.0)
        self.h_var = tk.DoubleVar(value=1.0)
        ttk.Label(self.helix_frame, text="Радіус (r):").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(self.helix_frame, textvariable=self.r_var, width=8, validate="key", validatecommand=self.vcmd).grid(
            row=0, column=1, sticky=tk.E)
        ttk.Label(self.helix_frame, text="Крок (h):").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(self.helix_frame, textvariable=self.h_var, width=8, validate="key", validatecommand=self.vcmd).grid(
            row=1, column=1, sticky=tk.E)

        # Параметри задачі Ерміта
        self.hermite_frame = ttk.LabelFrame(self.left_frame, text="Налаштування С1 Ерміта", padding=5)
        self.end_pos = [tk.DoubleVar(value=v) for v in [3.0, 1.0, 1.0]]
        self.start_dir = [tk.DoubleVar(value=v) for v in [1.0, 0.0, 2.0]]
        self.end_dir = [tk.DoubleVar(value=v) for v in [1.0, 2.0, 0.0]]
        self.show_dirs_var = tk.BooleanVar(value=True)
        self.show_walls_var = tk.BooleanVar(value=True)

        def add_vec_inputs(parent, label, vars_list, row):
            ttk.Label(parent, text=label).grid(row=row, column=0, columnspan=3, sticky=tk.W)
            for i, char in enumerate(['x', 'y', 'z']):
                ttk.Entry(parent, textvariable=vars_list[i], width=6, validate="key", validatecommand=self.vcmd).grid(row=row+1, column=i, padx=2)

        add_vec_inputs(self.hermite_frame, "Кінцева точка:", self.end_pos, 0)
        add_vec_inputs(self.hermite_frame, "Початковий напрям:", self.start_dir, 2)
        add_vec_inputs(self.hermite_frame, "Кінцевий напрям:", self.end_dir, 4)
        ttk.Checkbutton(self.hermite_frame, text="Показувати напрямки", variable=self.show_dirs_var).grid(row=6,
                                                                                                          column=0,
                                                                                                          columnspan=3,
                                                                                                          sticky=tk.W)
        ttk.Checkbutton(self.hermite_frame, text="Показувати стіночки", variable=self.show_walls_var).grid(row=7,
                                                                                                           column=0,
                                                                                                           columnspan=3,
                                                                                                           sticky=tk.W)

        # Спільна дискретизація
        self.grid_frame = ttk.LabelFrame(self.left_frame, text="Параметри моделювання", padding=5)
        self.grid_frame.pack(fill=tk.X, pady=(0, 10))

        self.n_label = ttk.Label(self.grid_frame, text="Кількість сегментів:")
        self.n_label.grid(row=0, column=0, sticky=tk.W, pady=2)
        self.segments_var = tk.IntVar(value=8)
        self.segments_scale = ttk.Scale(self.grid_frame, from_=2, to=64, variable=self.segments_var,
                                        orient=tk.HORIZONTAL, command=self.on_segments_change)
        self.segments_scale.grid(row=0, column=1, sticky=tk.EW, padx=5)
        self.segments_val = ttk.Label(self.grid_frame, text="8")
        self.segments_val.grid(row=0, column=2)

        ttk.Label(self.grid_frame, text="Даммі на сегмент:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.dummies_var = tk.IntVar(value=50)
        self.dummies_scale = ttk.Scale(self.grid_frame, from_=0, to=100, variable=self.dummies_var,
                                       orient=tk.HORIZONTAL, command=self.on_dummies_change)
        self.dummies_scale.grid(row=1, column=1, sticky=tk.EW, padx=5)
        self.dummies_val = ttk.Label(self.grid_frame, text="50")
        self.dummies_val.grid(row=1, column=2)

        ttk.Label(self.grid_frame, text="Ітерації уточнення:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.iters_var = tk.IntVar(value=2)
        self.iters_scale = ttk.Scale(self.grid_frame, from_=0, to=5, variable=self.iters_var, orient=tk.HORIZONTAL,
                                     command=lambda v: self.iters_val.config(text=str(int(float(v)))))
        self.iters_scale.grid(row=2, column=1, sticky=tk.EW, padx=5)
        self.iters_val = ttk.Label(self.grid_frame, text="2")
        self.iters_val.grid(row=2, column=2)

        ttk.Label(self.grid_frame, text="Деталізація відмальовки:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.subseg_var = tk.IntVar(value=25)
        self.subseg_scale = ttk.Scale(self.grid_frame, from_=10, to=50, variable=self.subseg_var, orient=tk.HORIZONTAL,
                                      command=lambda v: self.subseg_val.config(text=str(int(float(v)))))
        self.subseg_scale.grid(row=3, column=1, sticky=tk.EW, padx=5)
        self.subseg_val = ttk.Label(self.grid_frame, text="25")
        self.subseg_val.grid(row=3, column=2)

        # Режим виводу
        self.view_frame = ttk.LabelFrame(self.left_frame, text="Режим відображення", padding=5)
        self.view_frame.pack(fill=tk.X, pady=(0, 10))
        self.view_mode = tk.StringVar(value="all")
        for text, val in [("Тільки сплайни", "3d"), ("Тільки метрики", "metrics"), ("Комплексний вигляд", "all")]:
            ttk.Radiobutton(self.view_frame, text=text, value=val, variable=self.view_mode).pack(anchor=tk.W)

        self.compare_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.view_frame, text="Порівняти K/Q_cvi із M/Q", variable=self.compare_var).pack(
            anchor=tk.W, pady=(5, 0))

        self.show_legend_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.view_frame, text="Показувати легенду", variable=self.show_legend_var).pack(anchor=tk.W)

        self.show_nodes_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.view_frame, text="Показувати точки заміру", variable=self.show_nodes_var).pack(anchor=tk.W)

        # Керування
        self.btn_frame = ttk.Frame(self.left_frame)
        self.btn_frame.pack(fill=tk.X, pady=10)
        self.calc_btn = ttk.Button(self.btn_frame, text="Побудувати", command=self.start_calculation)
        self.calc_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))
        self.cancel_btn = ttk.Button(self.btn_frame, text="Скасувати", command=self.cancel_calculation,
                                     state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X)

        self.status_var = tk.StringVar(value="Готовий")
        ttk.Label(self.left_frame, textvariable=self.status_var, foreground="gray").pack(anchor=tk.W)

        # Таблиця результатів
        self.res_frame = ttk.LabelFrame(self.left_frame, text="Результати", padding=5)
        self.res_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        self.res_text = tk.Text(self.res_frame, height=12, width=35, bg=self.cget('bg'), relief=tk.FLAT,
                                font=('Consolas', 9))
        self.res_text.bind("<Key>", lambda e: "break")
        self.res_text.pack(fill=tk.BOTH, expand=True)

        # ГРАФІКИ
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        NavigationToolbar2Tk(self.canvas, self.right_frame).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.on_task_change()
        self.on_segments_change(8)

    def _validate_float(self, P):
        if P in ("", "-", ".", "-."):
            return True
        try:
            float(P)
            return True
        except ValueError:
            return False

    def on_task_change(self, event=None):
        task = self.task_var.get()
        self.helix_frame.pack_forget()
        self.hermite_frame.pack_forget()
        self.n_label.grid()
        self.segments_scale.grid()
        self.segments_val.grid()

        if task == "Хелікс":
            self.helix_frame.pack(fill=tk.X, pady=5, after=self.task_cb)
            self.on_segments_change(self.segments_var.get())  # Відновлюємо ліміти N
        elif task == "Задача Ерміта":
            self.hermite_frame.pack(fill=tk.X, pady=5, after=self.task_cb)
            self.n_label.grid_remove()
            self.segments_scale.grid_remove()
            self.segments_val.grid_remove()
            # Знімаємо обмеження для задачі Ерміта (ставимо абсолютний максимум)
            self.dummies_scale.config(to=MAX_TOTAL_DUMMIES)
        else:
            self.on_segments_change(self.segments_var.get())  # Відновлюємо ліміти N

    def on_segments_change(self, val):
        n = int(float(val))
        self.segments_val.config(text=str(n))

        # Динамічний ліміт даммі точок: M_max = 800 // N
        m_max = MAX_TOTAL_DUMMIES // n
        self.dummies_scale.config(to=m_max)

        # Встановлюємо повзунок рівно на середину нових меж
        mid_val = m_max // 2
        self.dummies_var.set(mid_val)
        self.dummies_val.config(text=str(mid_val))

    def on_dummies_change(self, val):
        self.dummies_val.config(text=str(int(float(val))))

    def start_calculation(self):
        # --- 1. ПЕРЕВІРКА ВАЛІДНОСТІ ВВОДУ ---
        try:
            # Спроба зчитати значення. Якщо поле порожнє або там лише мінус "-", виникне TclError
            r_val = self.r_var.get()
            h_val = self.h_var.get()
            end_p_vals = [v.get() for v in self.end_pos]
            s_dir_vals = [v.get() for v in self.start_dir]
            e_dir_vals = [v.get() for v in self.end_dir]
        except tk.TclError:
            messagebox.showwarning("Помилка вводу",
                                   "Будь ласка, заповніть всі числові поля коректними значеннями (не залишайте їх порожніми).")
            return

        # Перевірка на додатність для Хелікса
        if self.task_var.get() == "Хелікс" and (r_val <= 0 or h_val <= 0):
            messagebox.showwarning("Помилка вводу", "Параметри хелікса (r та h) мають бути строго додатними числами.")
            return

        # Перевірка на вектори для Ерміта
        if self.task_var.get() == "Задача Ерміта" and (
            (end_p_vals[0] == 0 and end_p_vals[1] == 0 and end_p_vals[2] == 0) or
            (s_dir_vals[0] == 0 and s_dir_vals[1] == 0 and s_dir_vals[2] == 0) or
            (e_dir_vals[0] == 0 and e_dir_vals[1] == 0 and e_dir_vals[2] == 0)
        ):
            messagebox.showwarning("Помилка вводу",
                                   "Напрямки та кінцева точка мають бути відміннми від нуля")
            return

        # --- 2. ЗАПУСК ОБЧИСЛЕНЬ ---

        self.cancel_flag.clear()
        self.calc_btn.config(state=tk.DISABLED)
        self.cancel_btn.config(state=tk.NORMAL)

        params = {
            'task': self.task_var.get(), 'seg_n': self.segments_var.get(),
            'dum_n': self.dummies_var.get(), 'iters': self.iters_var.get(),
            'subseg': self.subseg_var.get(), 'r': self.r_var.get(), 'h': self.h_var.get(),
            'end_p': [v.get() for v in self.end_pos],
            's_dir': [v.get() for v in self.start_dir],
            'e_dir': [v.get() for v in self.end_dir],
            'compare': self.compare_var.get()
        }
        threading.Thread(target=self._calculation_task, args=(params,), daemon=True).start()

    def cancel_calculation(self):
        self.cancel_flag.set()
        self.status_var.set("Скасування...")
        self.cancel_btn.config(state=tk.DISABLED)

    def _calculation_task(self, p):
        try:
            self.status_var.set("Визначення завдання...")

            task = p['task']
            is_herm = (task == "Задача Ерміта")

            if task == "Хелікс":
                real_p, real_s, real_kt, nodes, dummies, ts, te, reod, rcvi, _ = example_helix(p['r'], p['h'],
                                                                                               p['seg_n'])
            elif task == "Логарифмічна спіраль":
                real_p, real_s, real_kt, nodes, dummies, ts, te, reod, rcvi, _ = example_logarithmic(p['seg_n'])
            elif task == "Крива Pancake":
                real_p, real_s, real_kt, nodes, dummies, ts, te, reod, rcvi, _ = example_pancake(1.0, 1.0, p['seg_n'])
            elif task == "Вузол Trefoil":
                real_p, real_s, real_kt, nodes, dummies, ts, te, reod, rcvi, _ = example_knot(p['seg_n'])
            elif is_herm:
                real_p, nodes, dummies, ts, te = example_curve_between_walls(p['end_p'], p['s_dir'], p['e_dir'])

            if self.cancel_flag.is_set(): return
            self.status_var.set("Розрахунок параметрів сплайна...")

            add_d = [p['dum_n']] if p['dum_n'] > 0 else []
            w, axis, ls, final_n, dummy_idx = construct_smart_cbs(nodes, dummies, ts, te, add_d, p['iters'], cancel_flag=self.cancel_flag)

            if self.cancel_flag.is_set(): return
            self.status_var.set("Розрахунок метрик...")

            ss = get_cbs_s(w, ls, p['subseg'])
            curv, tors = get_cbs_curvature_and_torsion(w, ls, p['subseg'])

            if self.cancel_flag.is_set(): return

            tot_d = len(final_n) - len(dummies)
            use_mq = tot_d >= DUMMY_POINTS_N_TO_USE_MOMENTUM_AND_FORCE
            calc_mq = use_mq or p['compare']
            mom, force = get_cbs_momentum_and_force(w, ls, p['subseg']) if calc_mq else (None, None)

            if self.cancel_flag.is_set(): return

            eod = get_cbs_eod_by_momentum(ss, mom) if use_mq else get_cbs_eod(ss, curv)
            cvi = get_cbs_cvi_by_force(ss, force) if use_mq else get_cbs_cvi(ss, curv, tors)

            if self.cancel_flag.is_set(): return

            ui_data = {
                'nodes': final_n, 'dummy_idx': dummy_idx, 'w': w, 'axis': axis, 'ls': ls,
                'ss': ss, 'curv': curv, 'tors': tors, 'mom': mom, 'force': force, 'use_mq': use_mq,
                'real_p': real_p if not is_herm else None, 'real_kt': real_kt if not is_herm else None,
                'real_s': real_s if not is_herm else None, 'is_herm': is_herm, 'subseg': p['subseg'],
                'dum_n': p['dum_n'], 'ts': ts, 'te': te, 'wall_dist': p['end_p'][0] if is_herm else 0,
                'compare': p['compare']
            }

            task_upper = task.upper()
            text_data = f"=== КБС ===\nДовжина (L): {ss[-1]:.6f}\nEoD:         {eod:.6f}\nCVI:         {cvi:.6f}\n\n"
            if not is_herm:
                text_data += f"=== {task_upper} ===\nДовжина (L): {real_s[-1]:.6f}\nEoD:         {reod:.6f}\nCVI:         {rcvi:.6f}\n"

            self.status_var.set("Візуалізація...")
            self.after(0, self._update_ui, ui_data, text_data)
        except Exception as e:
            error_msg = str(e)

            if "Скасовано" in error_msg:
                self.after(0, lambda msg=error_msg: messagebox.showinfo("Скасовано", msg))
            else:
                self.after(0, lambda msg=error_msg: messagebox.showerror("Помилка", msg))
        finally:
            self.after(0, lambda: [self.calc_btn.config(state=tk.NORMAL), self.cancel_btn.config(state=tk.DISABLED),
                                   self.status_var.set("Готово")])

    def _update_ui(self, data, text_data):
        # Оновлення результатів з історією
        current_content = self.res_text.get(1.0, tk.END).strip()
        self.res_text.delete(1.0, tk.END)
        if current_content and "=== КБС ===" in current_content:
            # Відокремлюємо лише останній блок результатів для історії
            last_result = current_content.split("-" * 30)[0].strip()
            self.res_text.insert(tk.END, text_data + "\n" + "-" * 30 + "\nПопередній:\n" + last_result)
        else:
            self.res_text.insert(tk.END, text_data)

        self.fig.clf()
        mode = self.view_mode.get()

        if mode == "all":
            gs = GridSpec(2, 2, figure=self.fig, hspace=0.3, wspace=0.3)
            ax3d = self.fig.add_subplot(gs[:, 0], projection='3d')
            ax1 = self.fig.add_subplot(gs[0, 1])
            ax2 = self.fig.add_subplot(gs[1, 1])
        elif mode == "3d":
            ax3d = self.fig.add_subplot(111, projection='3d');
            ax1 = ax2 = None
        else:
            gs = GridSpec(2, 1, figure=self.fig, hspace=0.3)
            ax3d = None;
            ax1 = self.fig.add_subplot(gs[0, 0])
            ax2 = self.fig.add_subplot(gs[1, 0])

        if ax3d:
            plot_3d_cbs(ax3d, data['nodes'], data['dummy_idx'], data['w'], data['axis'], data['ls'], data['subseg'],
                        CBS_COLOR, show_nodes=self.show_nodes_var.get())

            if data['is_herm']:
                y_range = (min(data['nodes'][:, 1]), max(data['nodes'][:, 1]))
                z_range = (min(data['nodes'][:, 2]), max(data['nodes'][:, 2]))
                padding = 0.1 * max(y_range[1] - y_range[0], z_range[1] - z_range[0])
                y_range = (y_range[0] - padding, y_range[1] + padding)
                z_range = (z_range[0] - padding, z_range[1] + padding)

                if self.show_walls_var.get():
                    plot_yz_plane(ax3d, 0, y_range, z_range)
                    plot_yz_plane(ax3d, data['wall_dist'], y_range, z_range)

                if self.show_dirs_var.get():
                    s_dir = 3 * padding * data['ts']
                    ax3d.quiver(data['nodes'][0, 0], data['nodes'][0, 1], data['nodes'][0, 2], s_dir[0], s_dir[1],
                                s_dir[2], color='#5faa70aa', arrow_length_ratio=0.1)
                    e_dir = 3 * padding * data['te']
                    ax3d.quiver(data['nodes'][-1, 0], data['nodes'][-1, 1], data['nodes'][-1, 2], e_dir[0], e_dir[1],
                                e_dir[2], color='#5faa70aa', arrow_length_ratio=0.1)

            if data['real_p'] is not None:
                ax3d.plot3D(data['real_p'][:, 0], data['real_p'][:, 1], data['real_p'][:, 2], color=REAL_COLOR,
                            linestyle=':')

        if ax1 and ax2:
            sn = data['ss'] / data['ss'][-1]
            skip = (data['dum_n'] + 1) * data['subseg']
            node_sn = sn[::skip]

            # Графік 1 (Кривизна / Момент)
            ax1.set_xlabel("$s/L$")
            if data['compare'] and data['mom'] is not None:
                ax1.set_ylabel("$K \\approx \\sqrt{M_n^2 + M_{\\beta}^2}$")
                ax1.plot(sn, data['curv'], color=CBS_COLOR, alpha=0.5, label="Кривизна (КБС)")
                ax1.plot(sn, data['mom'], color='#800080', linestyle='--', label="Момент (КБС)")
                if self.show_nodes_var.get():
                    ymin = min(np.min(data['mom']), np.min(data['curv']))
                    ymax = max(np.max(data['mom']), np.max(data['curv']))
                    ax1.vlines(node_sn, ymin=ymin, ymax=ymax, color='#223322aa', linestyles='dashed')
            elif data['use_mq']:
                ax1.set_ylabel("$\\sqrt{M_n^2 + M_{\\beta}^2}$")
                ax1.plot(sn, data['mom'], color=CBS_COLOR, label="Момент (КБС)")
                if self.show_nodes_var.get():
                    ax1.vlines(node_sn, ymin=np.min(data['mom']), ymax=np.max(data['mom']), color='#223322aa', linestyles='dashed')
            else:
                ax1.set_ylabel("$K$")
                ax1.plot(sn, data['curv'], color=CBS_COLOR, label="Кривизна (КБС)")
                if self.show_nodes_var.get():
                    ax1.vlines(node_sn, ymin=np.min(data['curv']), ymax=np.max(data['curv']), color='#223322aa', linestyles='dashed')

            if data['real_kt'] is not None:
                ax1.plot(data['real_s'] / data['real_s'][-1], [k for k, _ in data['real_kt']], color=REAL_COLOR,
                         linestyle=':', label="Кривизна (Еталон)")

            if self.show_legend_var.get():
                ax1.legend()

            # Графік 2 (Сила / Апроксимація CVI)
            ax2.set_xlabel("$s/L$")
            f_app = np.sqrt((data['curv'] * data['tors']) ** 2 + np.gradient(data['curv'], data['ss']) ** 2)

            if data['compare'] and data['force'] is not None:
                ax2.set_ylabel("$\\sqrt{(KT)^2 + (K')^2} \\approx \\sqrt{Q_n^2 + Q_b^2}$")
                ax2.plot(sn, f_app, color=CBS_COLOR, alpha=0.5, label="CVI-сила (КБС)")
                ax2.plot(sn, data['force'], color='#800080', linestyle='--', label="Сила (КБС)")
                if self.show_nodes_var.get():
                    ymin = min(np.min(data['force']), np.min(f_app))
                    ymax = max(np.max(data['force']), np.max(f_app))
                    ax2.vlines(node_sn, ymin=ymin, ymax=ymax, color='#223322aa', linestyles='dashed')
            elif data['use_mq']:
                ax2.set_ylabel("$\\sqrt{Q_n^2 + Q_{\\beta}^2}$")
                ax2.plot(sn, data['force'], color=CBS_COLOR, label="Сила (КБС)")
                if self.show_nodes_var.get():
                    ax2.vlines(node_sn, ymin=np.min(data['force']), ymax=np.max(data['force']), color='#223322aa', linestyles='dashed')
            else:
                ax2.set_ylabel("$\\sqrt{(KT)^2 + (K')^2}$")
                ax2.plot(sn, f_app, color=CBS_COLOR, label="CVI-сила (КБС)")
                if self.show_nodes_var.get():
                    ax2.vlines(node_sn, ymin=np.min(f_app), ymax=np.max(f_app), color='#223322aa', linestyles='dashed')

            if data['real_kt'] is not None:
                r_c = np.array([k for k, _ in data['real_kt']]);
                r_t = np.array([t for _, t in data['real_kt']])
                r_f = np.sqrt((r_c * r_t) ** 2 + np.gradient(r_c, data['real_s']) ** 2)
                ax2.plot(data['real_s'] / data['real_s'][-1], r_f, color=REAL_COLOR, linestyle=':',
                         label="CVI-сила (Еталон)")

            if self.show_legend_var.get():
                ax2.legend()

        self.canvas.draw()


if __name__ == "__main__":
    CBSSystemApp().mainloop()