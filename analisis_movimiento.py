import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

class MotionAnalyzerApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Herramienta de Análisis de Movimiento")

        # --- Estado de la Aplicación ---
        self.video_path = None
        self.cap = None
        self.fps = 0
        self.dt = 0
        self.total_frames = 0
        self.start_frame_num = 0
        self.end_frame_num = 0
        self.frame_interactivo = None
        self.photo_image = None
        self.fase_actual = "INICIO"  # INICIO, TRIM, ESCALA, OBJETO, RASTREO, FIN
        
        # --- Variables de Interacción y Rastreo ---
        self.punto_inicial = None
        self.dibujo_temporal = None
        self.escala_bbox = None
        self.objeto_bbox = None
        self.pixeles_por_metro = 0
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.tiempos = []
        self.pos_x = []
        self.pos_y = []
        self.vel_mag = []
        self.acel_mag = []

        # --- Adaptación a la pantalla ---
        screen_width = master.winfo_screenwidth()
        screen_height = master.winfo_screenheight()
        # Estimar el ancho del panel de gráficos y el alto de los controles
        graphs_width_estimate = 450 
        controls_height_estimate = 150 
        self.max_video_width = screen_width - graphs_width_estimate
        self.max_video_height = screen_height - controls_height_estimate

        # --- Layout Principal ---
        # Frame superior para video y gráficos
        top_frame = tk.Frame(master)
        top_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Frame inferior para todos los controles
        bottom_controls_frame = tk.Frame(master)
        bottom_controls_frame.pack(side=tk.BOTTOM, fill=tk.X, expand=False)

        # Paneles dentro del frame superior
        self.video_frame = tk.Frame(top_frame)
        self.video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.graphs_frame = tk.Frame(top_frame, width=graphs_width_estimate)
        self.graphs_frame.pack(side=tk.RIGHT, fill=tk.Y, expand=False)
        self.graphs_frame.pack_propagate(False) # Evita que el frame se encoja

        # --- Widgets de Video ---
        self.canvas = tk.Canvas(self.video_frame, bg="black")
        self.canvas.pack(fill="both", expand=True)

        # --- Widgets de Gráficos (Matplotlib embebido) ---
        self.fig = Figure(figsize=(5, 7), dpi=90)
        self.fig.tight_layout(pad=3.0)
        
        self.ax_pos = self.fig.add_subplot(311)
        self.ax_vel = self.fig.add_subplot(312)
        self.ax_acel = self.fig.add_subplot(313)

        self.line_pos_x, = self.ax_pos.plot([], [], lw=2, label='Posición X')
        self.line_pos_y, = self.ax_pos.plot([], [], lw=2, label='Posición Y')
        self.line_vel, = self.ax_vel.plot([], [], lw=2, label='Velocidad')
        self.line_acel, = self.ax_acel.plot([], [], lw=2, label='Aceleración')
        
        for ax in [self.ax_pos, self.ax_vel, self.ax_acel]:
            ax.grid(True)
            ax.legend()
        
        self.ax_pos.set_ylabel("Posición (m)")
        self.ax_vel.set_ylabel("Velocidad (m/s)")
        self.ax_acel.set_ylabel("Aceleración (m/s²)")
        self.ax_acel.set_xlabel("Tiempo (s)")

        self.fig_canvas = FigureCanvasTkAgg(self.fig, master=self.graphs_frame)
        self.fig_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.fig_canvas.draw()

        # --- Widgets de Controles (en el frame inferior) ---
        self.status_label = tk.Label(bottom_controls_frame, text="Bienvenido. Por favor, carga un video para comenzar.", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.TOP, fill=tk.X)

        self.timeline_frame = tk.Frame(bottom_controls_frame)
        self.start_label = tk.Label(self.timeline_frame, text="Inicio:")
        self.start_slider = tk.Scale(self.timeline_frame, from_=0, to=100, orient=tk.HORIZONTAL, command=self.on_start_slider_update)
        self.end_label = tk.Label(self.timeline_frame, text="Fin:")
        self.end_slider = tk.Scale(self.timeline_frame, from_=0, to=100, orient=tk.HORIZONTAL, command=self.on_end_slider_update)

        control_frame = tk.Frame(bottom_controls_frame)
        control_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)

        self.btn_load = tk.Button(control_frame, text="Cargar Video", command=self.load_video)
        self.btn_load.pack(side=tk.LEFT)

        self.scale_label = tk.Label(control_frame, text=" Longitud Real (m):")
        self.scale_entry = tk.Entry(control_frame, width=10)
        
        self.btn_confirm = tk.Button(control_frame, text="Confirmar", command=self.confirm_action, state=tk.DISABLED)
        self.btn_confirm.pack(side=tk.RIGHT)
        
        self.btn_quit = tk.Button(control_frame, text="Salir", command=master.quit)
        self.btn_quit.pack(side=tk.LEFT, padx=5)

        # Bindings del ratón al canvas
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        # Ocultar widgets de timeline y escala inicialmente
        self.timeline_frame.pack_forget()
        self.scale_label.pack_forget()
        self.scale_entry.pack_forget()

    def reset_state(self):
        """Resetea el estado de la aplicación a sus valores iniciales."""
        if self.cap:
            self.cap.release()
        
        # Restablecer variables de estado y datos
        self.video_path = None
        self.cap = None
        self.fps = 0
        self.dt = 0
        self.fase_actual = "INICIO"
        self.punto_inicial = None
        self.dibujo_temporal = None
        self.escala_bbox = None
        self.objeto_bbox = None
        self.pixeles_por_metro = 0
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.tiempos, self.pos_x, self.pos_y, self.vel_mag, self.acel_mag = [], [], [], [], []

        # Limpiar y ocultar widgets
        self.canvas.delete("all")
        self.timeline_frame.pack_forget()
        self.scale_label.pack_forget()
        self.scale_entry.pack_forget()
        self.scale_entry.delete(0, tk.END)

        # Restablecer etiquetas y botones
        self.status_label.config(text="Bienvenido. Por favor, carga un video para comenzar.")
        self.btn_load.config(state=tk.NORMAL)
        self.btn_confirm.config(state=tk.DISABLED)

        # Limpiar gráficos
        self.line_pos_x.set_data([], [])
        self.line_pos_y.set_data([], [])
        self.line_vel.set_data([], [])
        self.line_acel.set_data([], [])
        for ax in [self.ax_pos, self.ax_vel, self.ax_acel]:
            ax.relim()
            ax.autoscale_view()
        self.fig_canvas.draw()

    def load_video(self):
        # Resetear estado al cargar un nuevo video
        self.reset_state()

        self.video_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if not self.video_path:
            self.status_label.config(text="Carga de video cancelada. Por favor, carga un video.")
            return

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir el archivo de video.")
            return

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.dt = 1 / self.fps
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.end_frame_num = self.total_frames -1
        
        ret, frame = self.cap.read()
        if ret:
            self.frame_interactivo = frame.copy()
            self.show_frame(self.frame_interactivo)
            self.prepare_fase_trim()
        else:
            messagebox.showerror("Error", "No se pudo leer el primer fotograma del video.")
            self.cap.release()

    def on_start_slider_update(self, val):
        start = int(val)
        end = self.end_slider.get()
        if start > end:
            self.end_slider.set(start)
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ret, frame = self.cap.read()
        if ret:
            self.show_frame(frame)

    def on_end_slider_update(self, val):
        end = int(val)
        start = self.start_slider.get()
        if end < start:
            self.start_slider.set(end)

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, end)
        ret, frame = self.cap.read()
        if ret:
            self.show_frame(frame)
        
    def prepare_fase_trim(self):
        self.fase_actual = "TRIM"
        self.status_label.config(text="FASE 1: Ajusta el inicio y fin del video. Luego pulsa 'Confirmar'.")
        self.btn_confirm.config(state=tk.NORMAL)
        
        # Configurar y mostrar sliders
        self.start_slider.config(to=self.total_frames - 1)
        self.start_slider.set(0)
        self.end_slider.config(to=self.total_frames - 1)
        self.end_slider.set(self.total_frames - 1)
        
        self.timeline_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)
        self.start_label.pack(side=tk.LEFT)
        self.start_slider.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.end_label.pack(side=tk.LEFT)
        self.end_slider.pack(side=tk.LEFT, expand=True, fill=tk.X)

    def show_frame(self, frame):
        orig_h, orig_w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        
        # Usar el tamaño máximo calculado para la visualización del video
        MAX_WIDTH, MAX_HEIGHT = self.max_video_width, self.max_video_height
        
        # Redimensionar la imagen (thumbnail la redimensiona in-place)
        img.thumbnail((MAX_WIDTH, MAX_HEIGHT), Image.LANCZOS)
        disp_w, disp_h = img.size

        # Calcular y guardar factores de escala
        self.scale_x = orig_w / disp_w
        self.scale_y = orig_h / disp_h

        self.photo_image = ImageTk.PhotoImage(image=img)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
        
        # Ajustar el tamaño del canvas al de la imagen reescalada
        # Esto previene que la ventana crezca indefinidamente
        self.canvas.config(width=disp_w, height=disp_h)

    def prepare_fase_escala(self):
        self.fase_actual = "ESCALA"
        self.status_label.config(text="FASE 2: Dibuja una línea sobre un objeto de tamaño conocido.")
        self.btn_confirm.config(state=tk.NORMAL)
        # Mostrar widgets de escala
        self.scale_label.pack(side=tk.LEFT, padx=(10, 0))
        self.scale_entry.pack(side=tk.LEFT)

    def on_mouse_down(self, event):
        if self.fase_actual in ["ESCALA", "OBJETO"]:
            self.punto_inicial = (event.x, event.y)

    def on_mouse_move(self, event):
        if self.punto_inicial and self.fase_actual in ["ESCALA", "OBJETO"]:
            if self.dibujo_temporal:
                self.canvas.delete(self.dibujo_temporal)
            
            if self.fase_actual == "ESCALA":
                self.dibujo_temporal = self.canvas.create_line(self.punto_inicial, (event.x, event.y), fill="green", width=2)
            else: # OBJETO
                self.dibujo_temporal = self.canvas.create_rectangle(self.punto_inicial, (event.x, event.y), outline="red", width=2)

    def on_mouse_up(self, event):
        if self.fase_actual == "ESCALA":
            self.escala_bbox = (self.punto_inicial, (event.x, event.y))
            self.punto_inicial = None
            self.status_label.config(text="Línea de escala dibujada. Introduce la longitud real y pulsa 'Confirmar'.")
        elif self.fase_actual == "OBJETO":
            x1, y1 = self.punto_inicial
            x2, y2 = event.x, event.y
            self.objeto_bbox = (min(x1, x2), min(y1, y2), abs(x1-x2), abs(y1-y2))
            self.punto_inicial = None
            self.status_label.config(text="Objeto seleccionado. Pulsa 'Confirmar' para iniciar el rastreo.")

    def confirm_action(self):
        if self.fase_actual == "TRIM":
            self.start_frame_num = self.start_slider.get()
            self.end_frame_num = self.end_slider.get()
            messagebox.showinfo("Línea de Tiempo", f"Análisis configurado desde el fotograma {self.start_frame_num} hasta el {self.end_frame_num}.")
            self.prepare_fase_escala()

        elif self.fase_actual == "ESCALA":
            if not self.escala_bbox:
                messagebox.showwarning("Atención", "Por favor, dibuja primero la línea de escala.")
                return
            
            try:
                longitud_real = float(self.scale_entry.get())
                if longitud_real <= 0: raise ValueError

                # Escalar los puntos de la línea al tamaño original del frame
                p1_scaled = (self.escala_bbox[0][0] * self.scale_x, self.escala_bbox[0][1] * self.scale_y)
                p2_scaled = (self.escala_bbox[1][0] * self.scale_x, self.escala_bbox[1][1] * self.scale_y)
                dist_pixeles = np.sqrt((p2_scaled[0] - p1_scaled[0])**2 + (p2_scaled[1] - p1_scaled[1])**2)
                
                if dist_pixeles == 0:
                    messagebox.showerror("Error", "La línea de escala no puede tener longitud cero.")
                    return

                self.pixeles_por_metro = dist_pixeles / longitud_real
                messagebox.showinfo("Calibración", f"Calibración completada: {self.pixeles_por_metro:.2f} px/metro.")
                self.prepare_fase_objeto()
            except ValueError:
                messagebox.showerror("Error", "Por favor, introduce un número positivo válido para la longitud.")

        elif self.fase_actual == "OBJETO":
            if not self.objeto_bbox:
                messagebox.showwarning("Atención", "Por favor, dibuja un rectángulo alrededor del objeto.")
                return
            
            # Escalar el bbox a las dimensiones originales del frame
            x, y, w, h = self.objeto_bbox
            scaled_bbox = (x * self.scale_x, y * self.scale_y, w * self.scale_x, h * self.scale_y)
            self.start_tracking(scaled_bbox)

    def prepare_fase_objeto(self):
        self.fase_actual = "OBJETO"
        self.show_frame(self.frame_interactivo) # Limpiar dibujos anteriores
        self.status_label.config(text="FASE 3: Dibuja un rectángulo alrededor del objeto a rastrear.")
        self.scale_label.pack_forget()
        self.scale_entry.pack_forget()
        self.timeline_frame.pack_forget()

    def prepare_fase_escala(self):
        self.fase_actual = "ESCALA"
        # Ir al fotograma de inicio para la calibración
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame_num)
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "No se pudo leer el fotograma de inicio seleccionado.")
            return
        self.frame_interactivo = frame.copy()
        self.show_frame(self.frame_interactivo)
        
        self.status_label.config(text="FASE 2: Dibuja una línea sobre un objeto de tamaño conocido.")
        # Ocultar sliders de timeline y mostrar widgets de escala
        self.timeline_frame.pack_forget()
        self.scale_label.pack(side=tk.LEFT, padx=(10, 0))
        self.scale_entry.pack(side=tk.LEFT)
        self.scale_entry.focus()

    def start_tracking(self, tracker_bbox):
        self.fase_actual = "RASTREO"
        self.status_label.config(text="FASE 4: Rastreo en progreso...")
        self.btn_confirm.config(state=tk.DISABLED)
        self.btn_load.config(state=tk.DISABLED)
        
        # Asegurarse que el video está en el fotograma de inicio para inicializar el tracker
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame_num)
        ret, frame_inicio = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "No se pudo leer el fotograma de inicio para el rastreo.")
            self.fase_actual = "OBJETO"
            return
        
        try:
            # Adaptarse a diferentes versiones de OpenCV
            if hasattr(cv2, 'legacy'):
                self.tracker = cv2.legacy.TrackerCSRT_create()
            else:
                self.tracker = cv2.TrackerCSRT_create()
        except AttributeError:
             messagebox.showerror("Error de OpenCV", 
                "Tu versión de OpenCV no es compatible o le falta el paquete 'opencv-contrib-python'.\n"
                "Intenta instalarlo con: pip install opencv-contrib-python-headless")
             self.reset_state()
             return

        # El bbox debe ser una tupla de enteros para el tracker
        int_bbox = tuple(map(int, tracker_bbox))
        
        success = self.tracker.init(frame_inicio, int_bbox)
        if not success:
            messagebox.showerror("Error de Rastreo", "No se pudo inicializar el rastreador en el objeto seleccionado.")
            self.prepare_fase_objeto()
            return

        self.posiciones_pixeles = []
        
        # Posicionar el video de nuevo por si acaso init lo movió
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame_num)
        self._update_frame()

    def _update_frame(self):
        if self.fase_actual != "RASTREO":
            return

        current_frame_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        if self.end_frame_num != 0 and current_frame_pos > self.end_frame_num:
            self.finish_tracking()
            return
            
        ret, frame = self.cap.read()
        if not ret:
            self.finish_tracking()
            return

        success, bbox = self.tracker.update(frame)

        if success:
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[0]+bbox[2]), int(bbox[1]+bbox[3])), (255, 0, 0), 2, 1)

            centro_x_px = bbox[0] + bbox[2] / 2
            centro_y_px = bbox[1] + bbox[3] / 2
            
            # Realizar cálculos en tiempo real
            current_time = current_frame_pos * self.dt
            self.tiempos.append(current_time)
            self.pos_x.append(centro_x_px / self.pixeles_por_metro)
            self.pos_y.append(centro_y_px / self.pixeles_por_metro)

            # Actualizar gráfico de posición
            self.line_pos_x.set_data(self.tiempos, self.pos_x)
            self.line_pos_y.set_data(self.tiempos, self.pos_y)
            self.ax_pos.relim()
            self.ax_pos.autoscale_view()

            # Calcular y graficar velocidad (si hay suficientes datos)
            if len(self.tiempos) > 1:
                dt_real = self.tiempos[-1] - self.tiempos[-2]
                if dt_real > 0:
                    vx = (self.pos_x[-1] - self.pos_x[-2]) / dt_real
                    vy = (self.pos_y[-1] - self.pos_y[-2]) / dt_real
                    self.vel_mag.append(np.sqrt(vx**2 + vy**2))
                    # El tiempo para la velocidad es el punto medio
                    tiempos_v = np.array(self.tiempos[:-1]) + np.diff(self.tiempos)/2
                    self.line_vel.set_data(tiempos_v, self.vel_mag)
                    self.ax_vel.relim()
                    self.ax_vel.autoscale_view()

            # Calcular y graficar aceleración (si hay suficientes datos)
            if len(self.vel_mag) > 1:
                tiempos_v = np.array(self.tiempos[:-1]) + np.diff(self.tiempos)/2
                dt_v = tiempos_v[-1] - tiempos_v[-2]
                if dt_v > 0:
                    acel = (self.vel_mag[-1] - self.vel_mag[-2]) / dt_v
                    self.acel_mag.append(acel)
                    # El tiempo para la aceleración es el punto medio de los tiempos de velocidad
                    tiempos_a = np.array(tiempos_v[:-1]) + np.diff(tiempos_v)/2
                    self.line_acel.set_data(tiempos_a, self.acel_mag)
                    self.ax_acel.relim()
                    self.ax_acel.autoscale_view()
            
            # Redibujar el canvas de los gráficos
            self.fig_canvas.draw()

        else:
            cv2.putText(frame, "Fallo en el rastreo", (100, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        # Actualizar la etiqueta de estado con el progreso
        if (self.end_frame_num - self.start_frame_num) > 0:
            progreso = (current_frame_pos - self.start_frame_num) / (self.end_frame_num - self.start_frame_num) * 100
            self.status_label.config(text=f"FASE 4: Rastreo en progreso... {progreso:.1f}%")

        self.show_frame(frame)
        self.master.after(1, self._update_frame)

    def finish_tracking(self):
        self.fase_actual = "FIN"
        self.status_label.config(text="FASE 5: Análisis completado.")
        self.btn_load.config(state=tk.NORMAL)

        if not self.vel_mag:
            messagebox.showinfo("Resultados", "Análisis finalizado. No hay suficientes datos para un resumen.")
            return

        # Calcular promedios para el resumen
        vel_media = np.mean(self.vel_mag) if self.vel_mag else 0
        acel_media = np.mean(self.acel_mag) if self.acel_mag else 0

        messagebox.showinfo("Resultados Finales", 
            f"Análisis completado.\n"
            f"Velocidad media: {vel_media:.3f} m/s\n"
            f"Aceleración media (magnitud): {acel_media:.3f} m/s^2")
        self.reset_state()


def main():
    root = tk.Tk()
    app = MotionAnalyzerApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()