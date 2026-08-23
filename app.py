import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import threading
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import core.optimizer as opt

# Configuración básica de CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class PortfolioOptimizerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Quantitative Risk Engine - Optimizador de Carteras")
        self.geometry("1200x750")
        self.minsize(1000, 650)

        # Variables de estado
        self.tickers = []
        self.capital = 10000.0
        self.horizonte_anios = 1.0
        self.perfiles = {}
        self.met = None
        self.pesos_optimos = None
        self.nombre_radiografia = ""
        self.matriz_corr = None
        self.hay_shorts = False

        # Renta fija manual: overrides por ticker {'E_R':.., 'Vol':..} y parámetros de Modo Estrés.
        # El multiplicador/correlaciones de estrés se aplican sobre el override del usuario
        # (o el default si no hay override), nunca reemplazan directamente ese valor.
        self.rf_overrides = {}
        self.modo_estres = False
        self.stress_vol_mult = 4.0
        self.stress_corr_rf_equity = 0.70
        self.stress_corr_rf_rf = 0.92

        self.retornos_activos = None
        self.retornos_mercado = None
        self.vector_er = None
        self.cov_matrix = None

        # Configuración del Grid Layout Principal
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ===== SIDEBAR (Izquierda) =====
        self.sidebar_frame = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(22, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="Quant Optimizer", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Tickers
        self.tickers_label = ctk.CTkLabel(self.sidebar_frame, text="Tickers (ej. SPY,AAPL,MSFT):", anchor="w")
        self.tickers_label.grid(row=1, column=0, padx=20, pady=(10, 0), sticky="w")
        self.tickers_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="SPY, QQQ, GLD")
        self.tickers_entry.grid(row=2, column=0, padx=20, pady=5, sticky="ew")

        # Configuración de Renta Fija Manual (overrides de E[R]/Vol por instrumento + Modo Estrés)
        self.rf_config_btn = ctk.CTkButton(self.sidebar_frame, text="⚙ Configurar Renta Fija",
                                            fg_color="gray30", hover_color="gray20",
                                            command=self.abrir_config_renta_fija)
        self.rf_config_btn.grid(row=3, column=0, padx=20, pady=(5, 0), sticky="ew")
        self.rf_status_label = ctk.CTkLabel(self.sidebar_frame, text="Modo Estrés: OFF",
                                             text_color="gray70", font=ctk.CTkFont(size=11))
        self.rf_status_label.grid(row=4, column=0, padx=20, pady=(2, 5), sticky="w")

        # Capital
        self.capital_label = ctk.CTkLabel(self.sidebar_frame, text="Capital ($):", anchor="w")
        self.capital_label.grid(row=5, column=0, padx=20, pady=(10, 0), sticky="w")
        self.capital_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="10000")
        self.capital_entry.grid(row=6, column=0, padx=20, pady=5, sticky="ew")
        self.capital_entry.insert(0, "10000")

        # Horizonte de Inversión
        self.horizonte_label = ctk.CTkLabel(self.sidebar_frame, text="Horizonte (Años, ej. 0.5):", anchor="w")
        self.horizonte_label.grid(row=7, column=0, padx=20, pady=(10, 0), sticky="w")
        self.horizonte_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="1")
        self.horizonte_entry.grid(row=8, column=0, padx=20, pady=5, sticky="ew")
        self.horizonte_entry.insert(0, "1")

        # Modo de Análisis
        self.modo_label = ctk.CTkLabel(self.sidebar_frame, text="Modo de Análisis:", anchor="w")
        self.modo_label.grid(row=9, column=0, padx=20, pady=(15, 0), sticky="w")
        self.modo_var = ctk.StringVar(value="A: Carteras Base")
        self.modo_menu = ctk.CTkOptionMenu(self.sidebar_frame, values=["A: Carteras Base", "B: Pesos Manuales", "C: Retorno Objetivo"], variable=self.modo_var, command=self.cambio_modo)
        self.modo_menu.grid(row=10, column=0, padx=20, pady=5, sticky="ew")

        # Campos dinámicos para Modo B
        self.pesos_label = ctk.CTkLabel(self.sidebar_frame, text="Pesos (ej. 0.4, 0.4, 0.2):", anchor="w")
        self.pesos_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="0.5, 0.5")

        # Campos dinámicos para Modo C
        self.target_label = ctk.CTkLabel(self.sidebar_frame, text="Retorno Objetivo (%):", anchor="w")
        self.target_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="15")
        self.tol_label = ctk.CTkLabel(self.sidebar_frame, text="Tolerancia (%):", anchor="w")
        self.tol_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="2")
        self.tol_entry.insert(0, "2")

        # Límites Invisibles (Modo A y C)
        self.limites_invisibles_var = ctk.StringVar(value="on")
        self.limites_switch = ctk.CTkSwitch(self.sidebar_frame, text="Aplicar límites estrictos", variable=self.limites_invisibles_var, onvalue="on", offvalue="off")
        self.limites_switch.grid(row=15, column=0, padx=20, pady=(15, 5), sticky="w")

        # Límites manuales (opcionales)
        self.limites_man_label = ctk.CTkLabel(self.sidebar_frame, text="Límites extra (ej. SMH:0.15):", anchor="w")
        self.limites_man_label.grid(row=16, column=0, padx=20, pady=(5, 0), sticky="w")
        self.limites_man_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="Opcional")
        self.limites_man_entry.grid(row=17, column=0, padx=20, pady=5, sticky="ew")

        # Botón Iniciar Optimización
        self.run_button = ctk.CTkButton(self.sidebar_frame, text="Iniciar Análisis", command=self.iniciar_analisis_thread)
        self.run_button.grid(row=18, column=0, padx=20, pady=20, sticky="ew")

        # Progreso
        self.status_label = ctk.CTkLabel(self.sidebar_frame, text="", text_color="yellow")
        self.status_label.grid(row=19, column=0, padx=20, pady=5)
        self.progressbar = ctk.CTkProgressBar(self.sidebar_frame)
        self.progressbar.grid(row=20, column=0, padx=20, pady=5, sticky="ew")
        self.progressbar.set(0)
        self.progressbar.grid_remove()  # Ocultar inicialmente

        # ===== MAIN FRAME (Derecha) =====
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # Tabs para resultados
        self.tabview = ctk.CTkTabview(self.main_frame)
        self.tabview.grid(row=0, column=0, sticky="nsew", padx=10, pady=10, rowspan=2)

        self.tabview.add("Resultados")
        self.tabview.add("Gráfico de Pesos")

        self.tabview.tab("Resultados").grid_columnconfigure(0, weight=1)
        self.tabview.tab("Resultados").grid_rowconfigure(1, weight=1)

        # Resultados - Header
        self.resultados_header = ctk.CTkFrame(self.tabview.tab("Resultados"))
        self.resultados_header.grid(row=0, column=0, sticky="ew", pady=10)

        # Dropdown para Perfil (solo para Modo A)
        self.perfil_var = ctk.StringVar(value="Balanceada")
        self.perfil_menu = ctk.CTkOptionMenu(self.resultados_header, values=["Agresiva", "Balanceada", "Conservadora"], variable=self.perfil_var, command=self.cambiar_perfil)
        self.perfil_menu.pack(side="left", padx=10, pady=10)
        self.perfil_menu.configure(state="disabled")

        self.export_btn = ctk.CTkButton(self.resultados_header, text="Exportar a Excel/PNG", command=self.exportar_reporte)
        self.export_btn.pack(side="right", padx=10, pady=10)
        self.export_btn.configure(state="disabled")

        # TextBox para mostrar las métricas
        self.textbox_resultados = ctk.CTkTextbox(self.tabview.tab("Resultados"), font=ctk.CTkFont(family="Consolas", size=14))
        self.textbox_resultados.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.textbox_resultados.insert("0.0", "Ingresa los parámetros y presiona 'Iniciar Análisis'.\n\nEl optimizador SLSQP calculará tu cartera usando Modelos CAPM y GARCH.")
        self.textbox_resultados.configure(state="disabled")

        # Frame para el gráfico en el tab "Gráfico de Pesos"
        self.canvas_frame = ctk.CTkFrame(self.tabview.tab("Gráfico de Pesos"))
        self.canvas_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.figure_canvas = None

        # Estado inicial UI
        self.cambio_modo("A: Carteras Base")
        self.actualizar_status_rf()

    def cambio_modo(self, modo):
        # Ocultar todo primero
        self.pesos_label.grid_remove()
        self.pesos_entry.grid_remove()
        self.target_label.grid_remove()
        self.target_entry.grid_remove()
        self.tol_label.grid_remove()
        self.tol_entry.grid_remove()
        self.limites_switch.grid_remove()
        self.limites_man_label.grid_remove()
        self.limites_man_entry.grid_remove()

        if modo == "A: Carteras Base":
            self.limites_switch.grid()
            self.limites_man_label.grid()
            self.limites_man_entry.grid()
        elif modo == "B: Pesos Manuales":
            self.pesos_label.grid(row=11, column=0, padx=20, pady=(5, 0), sticky="w")
            self.pesos_entry.grid(row=12, column=0, padx=20, pady=5, sticky="ew")
        elif modo == "C: Retorno Objetivo":
            self.target_label.grid(row=11, column=0, padx=20, pady=(5, 0), sticky="w")
            self.target_entry.grid(row=12, column=0, padx=20, pady=5, sticky="ew")
            self.tol_label.grid(row=13, column=0, padx=20, pady=(5, 0), sticky="w")
            self.tol_entry.grid(row=14, column=0, padx=20, pady=5, sticky="ew")
            self.limites_switch.grid(row=15, column=0, padx=20, pady=(15, 5), sticky="w")
            self.limites_man_label.grid(row=16, column=0, padx=20, pady=(5, 0), sticky="w")
            self.limites_man_entry.grid(row=17, column=0, padx=20, pady=5, sticky="ew")

    def update_status(self, message):
        # FIX: esta función se invoca desde el hilo secundario (ejecutar_analisis).
        # Tkinter no es thread-safe; tocar widgets fuera del hilo principal puede
        # corromper la UI o crashear de forma intermitente. Se agenda vía self.after
        # para que la actualización real ocurra siempre en el hilo principal,
        # igual que ya se hacía con finalizar_exito_* / finalizar_analisis_error.
        self.after(0, lambda m=message: self.status_label.configure(text=m))

    def parse_limites(self):
        txt = self.limites_man_entry.get().strip().upper()
        if not txt:
            return {}
        limites = {}
        try:
            pares = txt.split(',')
            for par in pares:
                t, l = par.split(':')
                limites[t.strip()] = float(l.strip())
            return limites
        except Exception:
            return None  # Error en formato

    def actualizar_status_rf(self):
        if self.modo_estres:
            self.rf_status_label.configure(
                text=f"Modo Estrés: ON (Vol x{self.stress_vol_mult:.1f})", text_color="#ffb86b"
            )
        else:
            self.rf_status_label.configure(text="Modo Estrés: OFF", text_color="gray70")

    def abrir_config_renta_fija(self):
        tickers_raw = self.tickers_entry.get()
        tickers_actuales = [t.strip().upper() for t in tickers_raw.split(',') if t.strip()]
        tickers_rf_detectados = [t for t in tickers_actuales if t in opt.RENTA_FIJA_MANUAL]

        dialog = ctk.CTkToplevel(self)
        dialog.title("Configurar Renta Fija Manual")
        dialog.geometry("480x560")
        dialog.grab_set()  # modal: bloquea la ventana principal hasta que se cierre

        ctk.CTkLabel(dialog, text="Parámetros por instrumento", font=ctk.CTkFont(weight="bold")).pack(padx=15, pady=(15, 5), anchor="w")

        entries_er = {}
        entries_vol = {}

        if not tickers_rf_detectados:
            ctk.CTkLabel(
                dialog,
                text=("No se detectaron tickers de renta fija manual en la lista actual.\n"
                      f"Disponibles: {', '.join(opt.RENTA_FIJA_MANUAL.keys())}"),
                text_color="gray70", justify="left", wraplength=440
            ).pack(padx=15, pady=10, anchor="w")
        else:
            header = ctk.CTkFrame(dialog, fg_color="transparent")
            header.pack(fill="x", padx=15, pady=(0, 5))
            ctk.CTkLabel(header, text="Ticker", width=100, anchor="w").pack(side="left")
            ctk.CTkLabel(header, text="E[R] (%)", width=90, anchor="w").pack(side="left")
            ctk.CTkLabel(header, text="Vol (%)", width=90, anchor="w").pack(side="left")

            for t in tickers_rf_detectados:
                override = self.rf_overrides.get(t, {})
                default_er = override.get('E_R', opt.RENTA_FIJA_MANUAL[t]['E_R']) * 100
                default_vol = override.get('Vol', opt.RENTA_FIJA_MANUAL[t]['Vol']) * 100

                fila = ctk.CTkFrame(dialog, fg_color="transparent")
                fila.pack(fill="x", padx=15, pady=3)
                ctk.CTkLabel(fila, text=t, width=100, anchor="w").pack(side="left")

                e_er = ctk.CTkEntry(fila, width=90)
                e_er.insert(0, f"{default_er:.2f}")
                e_er.pack(side="left", padx=(0, 10))
                entries_er[t] = e_er

                e_vol = ctk.CTkEntry(fila, width=90)
                e_vol.insert(0, f"{default_vol:.2f}")
                e_vol.pack(side="left")
                entries_vol[t] = e_vol

        ctk.CTkFrame(dialog, height=2, fg_color="gray30").pack(fill="x", padx=15, pady=15)

        ctk.CTkLabel(dialog, text="Modo Estrés (Renta Fija)", font=ctk.CTkFont(weight="bold")).pack(padx=15, pady=(0, 5), anchor="w")
        ctk.CTkLabel(
            dialog,
            text=("Recalcula el riesgo de TODOS los instrumentos de renta fija manual usando\n"
                  "el multiplicador y las correlaciones de abajo, sin tocar su E[R]. El\n"
                  "multiplicador se aplica sobre el Vol que hayas configurado arriba (o el\n"
                  "default, si no lo tocaste) — no lo reemplaza."),
            text_color="gray70", justify="left", font=ctk.CTkFont(size=11), wraplength=440
        ).pack(padx=15, pady=(0, 10), anchor="w")

        estres_var = ctk.StringVar(value="on" if self.modo_estres else "off")
        estres_switch = ctk.CTkSwitch(dialog, text="Activar Modo Estrés", variable=estres_var, onvalue="on", offvalue="off")
        estres_switch.pack(padx=15, pady=5, anchor="w")

        frame_mult = ctk.CTkFrame(dialog, fg_color="transparent")
        frame_mult.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(frame_mult, text="Multiplicador de Vol:", width=200, anchor="w").pack(side="left")
        e_mult = ctk.CTkEntry(frame_mult, width=80)
        e_mult.insert(0, f"{self.stress_vol_mult:.1f}")
        e_mult.pack(side="left")

        frame_corr_eq = ctk.CTkFrame(dialog, fg_color="transparent")
        frame_corr_eq.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(frame_corr_eq, text="Correlación Bono-Acción (estrés):", width=200, anchor="w").pack(side="left")
        e_corr_eq = ctk.CTkEntry(frame_corr_eq, width=80)
        e_corr_eq.insert(0, f"{self.stress_corr_rf_equity:.2f}")
        e_corr_eq.pack(side="left")

        frame_corr_rf = ctk.CTkFrame(dialog, fg_color="transparent")
        frame_corr_rf.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(frame_corr_rf, text="Correlación Bono-Bono (estrés):", width=200, anchor="w").pack(side="left")
        e_corr_rf = ctk.CTkEntry(frame_corr_rf, width=80)
        e_corr_rf.insert(0, f"{self.stress_corr_rf_rf:.2f}")
        e_corr_rf.pack(side="left")

        error_label = ctk.CTkLabel(dialog, text="", text_color="#ff6b6b", wraplength=440, justify="left")
        error_label.pack(padx=15, pady=(8, 0), anchor="w")

        def guardar():
            try:
                nuevos_overrides = dict(self.rf_overrides)
                for t in tickers_rf_detectados:
                    er_val = float(entries_er[t].get()) / 100
                    vol_val = float(entries_vol[t].get()) / 100
                    if vol_val <= 0:
                        raise ValueError(f"La volatilidad de {t} debe ser mayor a 0.")
                    nuevos_overrides[t] = {'E_R': er_val, 'Vol': vol_val}

                mult_val = float(e_mult.get())
                corr_eq_val = float(e_corr_eq.get())
                corr_rf_val = float(e_corr_rf.get())
                if mult_val <= 0:
                    raise ValueError("El multiplicador de Vol debe ser mayor a 0.")
                if not (0.0 <= corr_eq_val <= 1.0) or not (0.0 <= corr_rf_val <= 1.0):
                    raise ValueError("Las correlaciones de estrés deben estar entre 0 y 1.")

                self.rf_overrides = nuevos_overrides
                self.stress_vol_mult = mult_val
                self.stress_corr_rf_equity = corr_eq_val
                self.stress_corr_rf_rf = corr_rf_val
                self.modo_estres = (estres_var.get() == "on")

                self.actualizar_status_rf()
                dialog.destroy()
            except ValueError as e:
                error_label.configure(text=str(e))

        def restaurar_default():
            for t in tickers_rf_detectados:
                self.rf_overrides.pop(t, None)
                entries_er[t].delete(0, "end")
                entries_er[t].insert(0, f"{opt.RENTA_FIJA_MANUAL[t]['E_R'] * 100:.2f}")
                entries_vol[t].delete(0, "end")
                entries_vol[t].insert(0, f"{opt.RENTA_FIJA_MANUAL[t]['Vol'] * 100:.2f}")

        btn_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_frame.pack(fill="x", padx=15, pady=15, side="bottom")
        if tickers_rf_detectados:
            ctk.CTkButton(btn_frame, text="Restaurar defaults", command=restaurar_default,
                          fg_color="gray30", hover_color="gray20").pack(side="left")
        ctk.CTkButton(btn_frame, text="Guardar", command=guardar).pack(side="right")

    def iniciar_analisis_thread(self):
        tickers_raw = self.tickers_entry.get()
        capital_raw = self.capital_entry.get()
        horizonte_raw = self.horizonte_entry.get()

        if not tickers_raw:
            messagebox.showerror("Error", "Debes ingresar al menos un ticker.")
            return

        try:
            capital_val = float(capital_raw)
            horizonte_val = float(horizonte_raw) if horizonte_raw.strip() else 1.0
        except ValueError:
            messagebox.showerror("Error", "El capital y el horizonte deben ser números válidos.")
            return

        # FIX: validar signo. Un capital <= 0 o un horizonte <= 0 años no tiene sentido
        # económico y antes se propagaba silenciosamente hasta el VaR/CVaR en dólares.
        if capital_val <= 0:
            messagebox.showerror("Error", "El capital debe ser un número positivo.")
            return
        if horizonte_val <= 0:
            messagebox.showerror("Error", "El horizonte de inversión debe ser mayor a 0 años (ej. 0.5 para 6 meses).")
            return

        self.capital = capital_val
        self.horizonte_anios = horizonte_val  # FIX: ahora admite fracciones de año (antes forzaba int)

        self.tickers = [t.strip().upper() for t in tickers_raw.split(',') if t.strip()]
        modo = self.modo_var.get()

        if modo != "B: Pesos Manuales" and len(self.tickers) < 2:
            messagebox.showerror("Error", "Debes ingresar al menos dos tickers para optimizar (salvo pesos manuales).")
            return

        # Preparar UI para carga
        self.run_button.configure(state="disabled")
        self.progressbar.grid()
        self.progressbar.set(0)
        self.progressbar.start()

        # Iniciar hilo
        threading.Thread(target=self.ejecutar_analisis, args=(modo,), daemon=True).start()

    def ejecutar_analisis(self, modo):
        try:
            self.update_status("Descargando datos...")
            retornos_activos, retornos_mercado, tickers_rv = opt.obtener_datos(self.tickers)

            # Guardamos para uso posterior
            self.retornos_activos = retornos_activos
            self.retornos_mercado = retornos_mercado
            # FIX: faltaba "import pandas as pd" en este archivo; si obtener_datos
            # devolvía un DataFrame vacío (todos los activos fallaban al descargar),
            # esta línea explotaba con NameError y enmascaraba el error real.
            self.matriz_corr = retornos_activos.corr() if not retornos_activos.empty else pd.DataFrame()

            self.update_status("Calculando modelos CAPM y GARCH...")
            vector_er, cov_matrix = opt.calcular_modelos_predictivos(
                retornos_activos, retornos_mercado, self.tickers, tickers_rv,
                rf_overrides=self.rf_overrides,
                modo_estres=self.modo_estres,
                stress_vol_mult=self.stress_vol_mult,
                stress_corr_rf_equity=self.stress_corr_rf_equity,
                stress_corr_rf_rf=self.stress_corr_rf_rf,
                callback=self.update_status
            )

            self.vector_er = vector_er
            self.cov_matrix = cov_matrix

            usar_limites = self.limites_invisibles_var.get() == "on"
            limites_usuario = self.parse_limites()
            if limites_usuario is None and modo != "B: Pesos Manuales":
                raise ValueError("Formato de límites extra incorrecto. Usa TICKER:VALOR separados por coma.")

            if modo == "A: Carteras Base":
                self.update_status("Optimizando Frontera Eficiente (SLSQP)...")
                perfiles = opt.optimizar_cartera(
                    self.tickers, vector_er, cov_matrix,
                    limites_usuario=limites_usuario,
                    usar_limites_invisibles=usar_limites,
                    callback=self.update_status
                )
                self.perfiles = perfiles
                self.hay_shorts = False
                self.after(0, lambda: self.finalizar_exito_modo_a())

            elif modo == "B: Pesos Manuales":
                txt_pesos = self.pesos_entry.get().strip()
                if not txt_pesos:
                    raise ValueError("Debes ingresar los pesos.")

                try:
                    pesos_ingresados = np.array([float(w.strip()) for w in txt_pesos.split(',')])
                except ValueError:
                    raise ValueError("Los pesos deben ser números separados por coma (ej. 0.4, 0.4, 0.2).")

                if len(pesos_ingresados) != len(self.tickers):
                    raise ValueError(f"Ingresaste {len(pesos_ingresados)} pesos pero hay {len(self.tickers)} activos.")

                if not np.all(np.isfinite(pesos_ingresados)):
                    raise ValueError("Uno o más pesos ingresados no son números válidos.")

                # FIX: si la suma de pesos es ~0 (ej. cartera long-short "1, -1"), la
                # normalización original dividía por un número ~0 y contaminaba con
                # inf/nan todas las métricas posteriores (Sharpe, VaR, etc.) en silencio.
                suma_pesos = pesos_ingresados.sum()
                if abs(suma_pesos) < 1e-6:
                    raise ValueError(
                        "La suma de los pesos es ~0. No se puede normalizar una cartera sin exposición neta "
                        "(ej. 1 y -1 se cancelan). Ajusta los pesos para que sumen un valor distinto de cero."
                    )

                # FIX: se detectan posiciones cortas (pesos negativos) para advertir al
                # usuario y para que el gráfico de torta no las oculte sin explicación.
                hay_shorts = bool(np.any(pesos_ingresados < 0))

                if not np.isclose(suma_pesos, 1.0):
                    pesos_ingresados = pesos_ingresados / suma_pesos

                self.pesos_optimos = pesos_ingresados
                self.hay_shorts = hay_shorts
                self.nombre_radiografia = "CARTERA PERSONALIZADA (MANUAL)"
                if hay_shorts:
                    self.nombre_radiografia += " - INCLUYE POSICIONES CORTAS"
                self.after(0, lambda: self.finalizar_exito_general())

            elif modo == "C: Retorno Objetivo":
                try:
                    target = float(self.target_entry.get()) / 100
                    tol = float(self.tol_entry.get()) / 100
                except ValueError:
                    raise ValueError("El retorno objetivo y la tolerancia deben ser números.")

                if tol <= 0:
                    raise ValueError("La tolerancia debe ser mayor a 0.")

                self.update_status(f"Buscando retorno {target:.2%}...")
                pesos_optimos = opt.optimizar_cartera_objetivo(
                    self.tickers, vector_er, cov_matrix, target, tol,
                    limites_usuario=limites_usuario,
                    usar_limites_invisibles=usar_limites,
                    callback=self.update_status
                )

                self.pesos_optimos = pesos_optimos
                self.hay_shorts = False
                # FIX: doble escalado de porcentaje. "target" ya es una fracción (0.15);
                # el código original hacía target*100 (->15) y ADEMÁS aplicaba formato
                # ".2%" (que vuelve a multiplicar por 100), mostrando "1500.00%%".
                self.nombre_radiografia = f"OBJETIVO: {target:.2%} (Minimizando Varianza)"
                self.after(0, lambda: self.finalizar_exito_general())

        except Exception as e:
            self.after(0, lambda err=str(e): self.finalizar_analisis_error(err))

    def finalizar_analisis_error(self, error_msg):
        self.progressbar.stop()
        self.progressbar.grid_remove()
        self.run_button.configure(state="normal")
        self.update_status("")
        messagebox.showerror("Error durante el análisis", error_msg)

    def finalizar_exito_modo_a(self):
        self.progressbar.stop()
        self.progressbar.grid_remove()
        self.run_button.configure(state="normal")
        self.update_status("Análisis completado")

        self.perfil_menu.configure(state="normal")
        self.export_btn.configure(state="normal")

        # Mostrar el perfil seleccionado por defecto (Balanceada)
        self.perfil_var.set("Balanceada")
        self.cambiar_perfil("Balanceada")

    def finalizar_exito_general(self):
        # Para modos B y C, no hay dropdown de perfil
        self.progressbar.stop()
        self.progressbar.grid_remove()
        self.run_button.configure(state="normal")
        self.update_status("Análisis completado")

        self.perfil_menu.configure(state="disabled")
        self.export_btn.configure(state="normal")

        # Calcular y mostrar
        self.calcular_y_mostrar_metricas()

    def cambiar_perfil(self, seleccion):
        if not self.perfiles: return
        cartera = self.perfiles[seleccion]
        # El objeto devuelto por opt.optimizar_cartera es un pd.Series
        self.pesos_optimos = cartera[self.tickers].values
        self.hay_shorts = False
        self.nombre_radiografia = f"Cartera {seleccion}"
        self.calcular_y_mostrar_metricas()

    def calcular_y_mostrar_metricas(self):
        corr_beta_activa = self.stress_corr_rf_equity if self.modo_estres else opt.CORRELACION_ESTRES_RF_EQUITY
        self.met = opt.calcular_metricas_avanzadas(
            self.pesos_optimos, self.vector_er, self.cov_matrix,
            self.retornos_activos, self.retornos_mercado, self.tickers, self.capital, self.horizonte_anios,
            corr_rf_equity_para_beta=corr_beta_activa
        )
        if self.modo_estres and "[MODO ESTRÉS" not in self.nombre_radiografia:
            self.nombre_radiografia += f" [MODO ESTRÉS x{self.stress_vol_mult:.1f}]"
        self.mostrar_resultados()
        self.dibujar_grafico()

    def mostrar_resultados(self):
        texto = f"=== RADIOGRAFÍA DE RIESGO: {self.nombre_radiografia.upper()} ===\n\n"

        # FIX: avisos metodológicos explícitos en vez de números "precisos" engañosos.
        if self.met.get('Caveat_RF_DD'):
            texto += ("⚠ NOTA: Esta cartera incluye renta fija sin serie de precios de mercado "
                      "descargable. El Max Drawdown histórico modela esos instrumentos con retorno "
                      "diario constante (sin volatilidad realizada), por lo que probablemente "
                      "SUBESTIMA la caída máxima real de la cartera.\n\n")
        if self.hay_shorts:
            texto += ("⚠ NOTA: La cartera incluye posiciones cortas (pesos negativos). El gráfico de "
                      "torta solo puede representar posiciones largas; revisa la tabla de pesos abajo "
                      "para el detalle completo.\n\n")

        overrides_activos = {t: v for t, v in self.rf_overrides.items() if t in self.tickers}
        if overrides_activos:
            texto += "ℹ Renta fija con parámetros personalizados: " + ", ".join(
                f"{t} (E[R]={v['E_R']:.1%}, Vol={v['Vol']:.1%})" for t, v in overrides_activos.items()
            ) + "\n\n"

        texto += "[ VISIÓN MACRO: EL PORTAFOLIO ]\n"
        texto += f"Retorno Esperado E[R]:    {self.met['Retorno']:.2%} (Anualizado, CAPM)\n"
        texto += f"Volatilidad:              {self.met['Volatilidad']:.2%}\n"
        texto += f"Ratio de Sharpe:          {self.met['Sharpe']:.4f}\n"
        texto += f"Ratio de Sortino:         {self.met['Sortino']:.4f}\n"
        texto += f"Beta del Portafolio:      {self.met['Beta_Port']:.2f}\n"
        texto += f"Maximum Drawdown (Hist):  {self.met['Max_DD']:.2%}\n"
        texto += f"VaR (95% a {self.met['Horizonte']:.2f} años):   -${self.met['VaR']:,.2f} USD\n"
        texto += f"CVaR (95% a {self.met['Horizonte']:.2f} años):  -${self.met['CVaR']:,.2f} USD\n\n"

        texto += "[ VISIÓN MICRO: DESCOMPOSICIÓN DE ACTIVOS ]\n"
        texto += f"{'Ticker':<8} | {'Peso':<8} | {'Beta Ind':<10} | {'Aporte Riesgo(MRC)':<25}\n"
        texto += "-" * 65 + "\n"
        for t, w, b, mrc in zip(self.tickers, self.pesos_optimos, self.met['Betas_Ind'], self.met['MRC']):
            texto += f"{t:<8} | {w:>7.2%} | {b:>8.2f}   | {mrc:>7.2%} del riesgo total\n"

        texto += "\n\n[ MATRIZ DE CORRELACIÓN HISTÓRICA ]\n"
        df_corr_format = self.matriz_corr.copy()
        for col in df_corr_format.columns:
            df_corr_format[col] = df_corr_format[col].apply(lambda x: f"{x:5.2f}")
        texto += df_corr_format.to_string()

        self.textbox_resultados.configure(state="normal")
        self.textbox_resultados.delete("0.0", "end")
        self.textbox_resultados.insert("0.0", texto)
        self.textbox_resultados.configure(state="disabled")

    def dibujar_grafico(self):
        # Limpiar gráfico anterior si existe
        if self.figure_canvas:
            self.figure_canvas.get_tk_widget().destroy()

        # Crear figura
        fig, ax = plt.subplots(figsize=(6, 5), facecolor='#2b2b2b')
        ax.set_facecolor('#2b2b2b')

        pesos_filtrados = [p for p in self.pesos_optimos if p > 0.001]
        tickers_filtrados = [self.tickers[i] for i in range(len(self.tickers)) if self.pesos_optimos[i] > 0.001]
        # FIX: las posiciones cortas (pesos negativos) no pueden representarse en una
        # torta; antes se descartaban en silencio y los porcentajes dejaban de sumar
        # 100% sin ninguna indicación visual. Ahora se listan aparte, explícitamente.
        shorts_filtrados = [(self.tickers[i], self.pesos_optimos[i]) for i in range(len(self.tickers)) if self.pesos_optimos[i] < -0.001]

        if pesos_filtrados:
            wedges, texts, autotexts = ax.pie(
                pesos_filtrados, labels=tickers_filtrados, autopct='%1.1f%%',
                startangle=90, colors=plt.cm.tab20.colors,
                wedgeprops={'edgecolor': 'white'}
            )
            for text in texts:
                text.set_color('white')
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_weight('bold')
        else:
            ax.text(0.5, 0.5, "Sin posiciones largas para graficar", color='white',
                    ha='center', va='center', transform=ax.transAxes)

        ax.set_title(f"Asignación de Capital - {self.nombre_radiografia}", color='white', fontsize=10)

        if shorts_filtrados:
            nota = "Posiciones cortas (no incluidas en el gráfico): " + ", ".join(f"{t}: {w:.1%}" for t, w in shorts_filtrados)
            fig.text(0.5, 0.02, nota, ha='center', color='#ff6b6b', fontsize=8, wrap=True)

        # Embed in Tkinter
        self.figure_canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        self.figure_canvas.draw()
        self.figure_canvas.get_tk_widget().pack(fill="both", expand=True)

    def exportar_reporte(self):
        if self.met is None: return
        try:
            ruta_xlsx, ruta_png = opt.generar_reportes(
                self.tickers, self.pesos_optimos, self.met,
                self.matriz_corr, self.nombre_radiografia
            )
            ruta_absoluta = os.path.abspath("Reportes_cuantitativos")
            messagebox.showinfo("Exportación Exitosa", f"Archivos guardados en:\n{ruta_absoluta}")
        except Exception as e:
            messagebox.showerror("Error al exportar", str(e))

if __name__ == "__main__":
    app = PortfolioOptimizerApp()
    app.mainloop()
