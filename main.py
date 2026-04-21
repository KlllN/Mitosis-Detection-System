import sys
import os
import cv2
import csv
import json
import numpy as np
from datetime import datetime

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QGridLayout, QPushButton, QLabel, QFileDialog, 
                             QMessageBox, QTabWidget, QProgressBar, QTableWidget, 
                             QTableWidgetItem, QHeaderView, QSizePolicy, QDialog, QScrollArea)
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon, QCursor
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPoint

try:
    from ultralytics import YOLO
except ImportError:
    QMessageBox.critical(None, "Error", "Library 'ultralytics' not found.")
    sys.exit(1)

CONF_THRES = 0.20
IMG_SIZE = 1280
MODEL_NAME = "best.pt"
ICON_NAME = "logo.ico"
HISTORY_FILE = "app_history.json" 
MAX_HISTORY_CACHE = 10 

# --- ФУНКЦИЯ ДЛЯ ПОИСКА РЕСУРСОВ (ВНУТРИ EXE) ---
def resource_path(relative_path):
    """ Получает абсолютный путь к ресурсу, работает для dev и для PyInstaller """
    try:
        # PyInstaller создает временную папку и хранит путь в _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)


class DraggableLabel(QLabel):
    def __init__(self, parent_scroll_area):
        super().__init__()
        self.scroll_area = parent_scroll_area
        self.last_mouse_pos = QPoint()
        self.setMouseTracking(True)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            self.last_mouse_pos = event.globalPos()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            delta = event.globalPos() - self.last_mouse_pos
            self.last_mouse_pos = event.globalPos()
            
            hbar = self.scroll_area.horizontalScrollBar()
            vbar = self.scroll_area.verticalScrollBar()
            
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())

    def mouseReleaseEvent(self, event):
        self.setCursor(QCursor(Qt.ArrowCursor))


class ImageViewerDialog(QDialog):
    def __init__(self, pixmap, title="Detail View"):
        super().__init__()
        self.setWindowTitle(title)
        self.setGeometry(100, 100, 1200, 800)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        
        # Установка иконки через resource_path
        self.setWindowIcon(QIcon(resource_path(ICON_NAME)))
        
        self.pixmap_full = pixmap
        self.scale_factor = 1.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        toolbar = QWidget()
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(10, 5, 10, 5)
        
        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setFixedSize(40, 40)
        btn_zoom_in.setFont(QFont("Arial", 14, QFont.Bold))
        btn_zoom_in.clicked.connect(self.zoom_in)
        
        btn_zoom_out = QPushButton("-")
        btn_zoom_out.setFixedSize(40, 40)
        btn_zoom_out.setFont(QFont("Arial", 14, QFont.Bold))
        btn_zoom_out.clicked.connect(self.zoom_out)
        
        btn_reset = QPushButton("Сбросить")
        btn_reset.setFixedHeight(40)
        btn_reset.clicked.connect(self.fit_to_window)

        tb_layout.addWidget(btn_zoom_out)
        tb_layout.addWidget(btn_zoom_in)
        tb_layout.addWidget(btn_reset)
        tb_layout.addStretch()
        
        layout.addWidget(toolbar)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setStyleSheet("background-color: #202020;")
        
        self.img_label = DraggableLabel(self.scroll_area)
        self.img_label.setPixmap(self.pixmap_full)
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setScaledContents(True)
        
        self.scroll_area.setWidget(self.img_label)
        layout.addWidget(self.scroll_area)

        from PyQt5.QtCore import QTimer
        QTimer.singleShot(0, self.fit_to_window)

    def fit_to_window(self):
        scroll_size = self.scroll_area.size()
        img_size = self.pixmap_full.size()
        ratio_w = scroll_size.width() / img_size.width()
        ratio_h = scroll_size.height() / img_size.height()
        self.scale_factor = min(ratio_w, ratio_h) * 0.95
        self.update_image_size()

    def zoom_in(self):
        self.scale_factor *= 1.25
        self.update_image_size()

    def zoom_out(self):
        self.scale_factor *= 0.8
        self.update_image_size()

    def wheelEvent(self, event):
        if event.angleDelta().y() > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def update_image_size(self):
        if self.scale_factor < 0.05: self.scale_factor = 0.05
        if self.scale_factor > 20.0: self.scale_factor = 20.0
        
        new_size = self.pixmap_full.size() * self.scale_factor
        self.img_label.setFixedSize(new_size)


class AspectRatioLabel(QLabel):
    double_clicked = pyqtSignal(QPixmap)

    def __init__(self, placeholder_text="No Data", parent=None):
        super().__init__(parent)
        self.placeholder_text = placeholder_text
        self.pixmap_original = None
        
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 1px solid #444; background-color: #202020; color: #666;")
        self.setText(placeholder_text)
        self.setFont(QFont("Arial", 9))
        
        self.setMinimumSize(1, 1) 
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setScaledContents(False)

    def set_cv_image(self, cv_img):
        if cv_img is None: return
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.pixmap_original = QPixmap.fromImage(qimg)
        self.update_display()

    def resizeEvent(self, event):
        self.update_display()
        super().resizeEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.pixmap_original:
            self.double_clicked.emit(self.pixmap_original)

    def update_display(self):
        if self.pixmap_original:
            size = self.size()
            scaled = self.pixmap_original.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            super().setPixmap(scaled)
        else:
            self.setText(self.placeholder_text)

    def clear_content(self):
        self.pixmap_original = None
        self.clear()
        self.setText(self.placeholder_text)


class BatchProcessThread(QThread):
    progress_signal = pyqtSignal(int)
    log_signal = pyqtSignal(str, int, int, str)
    finished_signal = pyqtSignal(str, int, int, int, int)

    def __init__(self, file_paths, model, save_path):
        super().__init__()
        self.file_paths = file_paths
        self.model = model
        self.save_path = save_path
        self.is_running = True

    def run(self):
        results_data = []
        total_files = len(self.file_paths)
        sum_mitosis = 0
        sum_cells = 0
        processed_count = 0

        for i, file_path in enumerate(self.file_paths):
            if not self.is_running: break
            
            filename = os.path.basename(file_path)
            try:
                img = cv2.imread(file_path)
                if img is None: continue

                img = cv2.bilateralFilter(img, 9, 75, 75)
                
                results = self.model.predict(img, conf=CONF_THRES, imgsz=IMG_SIZE, verbose=False)
                res = results[0]

                mitosis_count = 0
                total_cells = len(res.boxes)

                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    class_name = self.model.names[cls_id]
                    if "interphase" not in class_name.lower():
                        mitosis_count += 1
                
                sum_mitosis += mitosis_count
                sum_cells += total_cells

                grade = "Grade 1"
                if 6 <= mitosis_count <= 15: grade = "Grade 2"
                elif mitosis_count > 15: grade = "Grade 3"

                self.log_signal.emit(filename, mitosis_count, total_cells, grade)
                results_data.append([filename, mitosis_count, total_cells, grade, file_path])
                
                processed_count += 1

            except Exception as e:
                print(f"Error processing {filename}: {e}")

            progress = int((i + 1) / total_files * 100)
            self.progress_signal.emit(progress)

        try:
            with open(self.save_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["Filename", "Mitosis Count", "Total Cells", "Grade", "FullPath"])
                writer.writerows(results_data)
            
            self.finished_signal.emit(self.save_path, sum_mitosis, sum_cells, processed_count, total_files)
        except Exception as e:
            self.finished_signal.emit(str(e), 0, 0, 0, 0)

    def stop(self):
        self.is_running = False


class MitosisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mitosis")
        self.setGeometry(100, 100, 1400, 900)
        
        # Установка иконки через resource_path
        self.setWindowIcon(QIcon(resource_path(ICON_NAME)))
        
        self.history_data = self.load_history()
        self.model = None
        self.load_model()

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tab_single = QWidget()
        self.init_single_tab()
        self.tabs.addTab(self.tab_single, "Одиночный анализ")

        self.tab_batch = QWidget()
        self.init_batch_tab()
        self.tabs.addTab(self.tab_batch, "Пакетная обработка")
        
        self.tab_history = QWidget()
        self.init_history_tab()
        self.tabs.addTab(self.tab_history, "Журнал")

        self.tab_about = QWidget()
        self.init_about_tab()
        self.tabs.addTab(self.tab_about, "О программе")

        self.cv_image = None
        self.cv_original_raw = None
        self.current_file_path = None

    def load_model(self):
        # Используем универсальный поиск пути
        model_full_path = resource_path(MODEL_NAME)

        try:
            if not os.path.exists(model_full_path):
                raise FileNotFoundError
            self.model = YOLO(model_full_path)
        except Exception:
            QMessageBox.critical(self, "Error", f"Model file not found at:\n{model_full_path}")
            sys.exit(1)

    def load_history(self):
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return []
        return []

    def save_history(self):
        single_analysis_count = 0
        for i in range(len(self.history_data)):
            record = self.history_data[i]
            if record["type"] == "Single":
                single_analysis_count += 1
                if single_analysis_count > MAX_HISTORY_CACHE:
                    record["full_path"] = "" 
                    self.history_data[i] = record
        
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.history_data, f, indent=4, ensure_ascii=False)
        self.update_history_table()

    def add_to_history(self, type_analysis, name, result_summary, full_path=""):
        record = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "type": type_analysis,
            "name": name,
            "result": result_summary,
            "full_path": full_path
        }
        self.history_data.insert(0, record)
        self.save_history()

    def init_single_tab(self):
        layout = QVBoxLayout(self.tab_single)
        
        controls = QHBoxLayout()
        btn_load = QPushButton("Открыть")
        btn_load.clicked.connect(self.open_image_dialog)
        btn_load.setToolTip("Загрузить изображение для анализа.") 

        btn_run = QPushButton("Анализировать")
        btn_run.clicked.connect(lambda: self.run_single_analysis(save_to_history=True))
        btn_run.setToolTip("Запустить поиск митозов на изображении.") 

        controls.addWidget(btn_load)
        controls.addWidget(btn_run)
        controls.addStretch()
        
        grid_content = QWidget()
        self.grid = QGridLayout(grid_content)
        self.grid.setSpacing(5) 
        self.grid.setContentsMargins(0, 0, 0, 0)

        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, 1)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1)

        c1, self.lbl_orig = self.create_smart_group("1. Оригинал")
        c2, self.lbl_processed = self.create_smart_group("2. Билатеральный и Сплайн")
        c3, self.lbl_all = self.create_smart_group("3. Все детекции")
        c4, self.lbl_heatmap = self.create_smart_group("4. Результат")

        self.lbl_orig.double_clicked.connect(self.show_full_size_image)
        self.lbl_processed.double_clicked.connect(self.show_full_size_image)
        self.lbl_all.double_clicked.connect(self.show_full_size_image)
        self.lbl_heatmap.double_clicked.connect(self.show_full_size_image)

        self.grid.addWidget(c1, 0, 0)
        self.grid.addWidget(c2, 0, 1)
        self.grid.addWidget(c3, 1, 0)
        self.grid.addWidget(c4, 1, 1)

        layout.addLayout(controls)
        layout.addWidget(grid_content, stretch=1)
        
        self.lbl_result_text = QLabel("Загрузите изображение.")
        self.lbl_result_text.setStyleSheet("font-size: 14px; padding: 10px; background: #f0f0f0; border-top: 1px solid #ccc;")
        self.lbl_result_text.setFixedHeight(120) 
        layout.addWidget(self.lbl_result_text)

    def show_full_size_image(self, pixmap):
        viewer = ImageViewerDialog(pixmap, "Детальный просмотр")
        viewer.exec_() 

    def create_smart_group(self, title):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)

        title_lbl = QLabel(title)
        title_lbl.setAlignment(Qt.AlignCenter)
        title_lbl.setFont(QFont("Arial", 10, QFont.Bold))
        title_lbl.setStyleSheet("background-color: #ddd; padding: 2px;")
        title_lbl.setFixedHeight(25)

        smart_img = AspectRatioLabel()

        layout.addWidget(title_lbl)
        layout.addWidget(smart_img)

        return widget, smart_img

    def open_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выбор фото", "", "Images (*.jpg *.png *.jpeg *.tif)")
        if path:
            self.load_image_from_path(path)

    def load_image_from_path(self, path):
        if not os.path.exists(path):
            QMessageBox.warning(self, "Ошибка", f"Файл не найден:\n{path}")
            return
            
        self.current_file_path = path
        self.cv_original_raw = cv2.imread(path)
        
        self.lbl_orig.set_cv_image(self.cv_original_raw)
        
        processed = cv2.bilateralFilter(self.cv_original_raw, 9, 75, 75)
        processed = cv2.resize(processed, (processed.shape[1], processed.shape[0]), interpolation=cv2.INTER_CUBIC)
        self.cv_image = processed
        
        self.lbl_processed.set_cv_image(self.cv_image)
        
        self.lbl_result_text.setText("Готов к анализу.")
        
        self.lbl_all.clear_content()
        self.lbl_heatmap.clear_content()

    def run_single_analysis(self, save_to_history=True):
        if self.cv_image is None or self.model is None: 
            QMessageBox.warning(self, "Ошибка", "Изображение не загружено.")
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            results = self.model.predict(self.cv_image, conf=CONF_THRES, imgsz=IMG_SIZE, verbose=False)
            res = results[0]

            self.lbl_all.set_cv_image(res.plot())

            mitosis_count = 0
            mitosis_img = self.cv_image.copy()
            heatmap_mask = np.zeros(self.cv_image.shape[:2], dtype=np.uint8)

            total_cells = len(res.boxes)

            for box in res.boxes:
                cls_id = int(box.cls[0])
                name = self.model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if "interphase" not in name.lower():
                    mitosis_count += 1
                    cv2.rectangle(mitosis_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
                    radius = int(max(x2-x1, y2-y1))
                    cv2.circle(heatmap_mask, ((x1+x2)//2, (y1+y2)//2), radius, (255), -1)

            overlay = cv2.addWeighted(mitosis_img, 0.6, cv2.applyColorMap(cv2.GaussianBlur(heatmap_mask, (151, 151), 0), cv2.COLORMAP_JET), 0.4, 0)
            self.lbl_heatmap.set_cv_image(overlay)

            grade = "Grade 1" if mitosis_count <= 5 else "Grade 2" if mitosis_count <= 15 else "Grade 3"
            color = "green" if mitosis_count <= 5 else "orange" if mitosis_count <= 15 else "red"
            
            self.lbl_result_text.setText(f"<h3>Результат:</h3>Митозов: {mitosis_count} | Всего клеток: {total_cells}<br><br><b style='color:{color}; font-size: 16px;'>Прогноз: {grade}</b>")

            if save_to_history and self.current_file_path:
                self.add_to_history("Single", os.path.basename(self.current_file_path), f"Митозов: {mitosis_count} ({grade})", self.current_file_path)

        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def init_batch_tab(self):
        layout = QVBoxLayout(self.tab_batch)
        h_layout = QHBoxLayout()
        btn_folder = QPushButton("Выбрать папку")
        btn_folder.clicked.connect(self.select_batch_folder)
        btn_folder.setToolTip("Выбрать директорию с изображениями.") 

        self.btn_start_batch = QPushButton("Начать и сохранить...")
        self.btn_start_batch.clicked.connect(self.start_batch)
        self.btn_start_batch.setEnabled(False)
        self.btn_start_batch.setToolTip("Запустить пакетную обработку и сохранить отчет.") 

        self.btn_stop_batch = QPushButton("Стоп")
        self.btn_stop_batch.clicked.connect(self.stop_batch)
        self.btn_stop_batch.setEnabled(False)
        self.btn_stop_batch.setToolTip("Остановить обработку.")

        h_layout.addWidget(btn_folder)
        h_layout.addWidget(self.btn_start_batch)
        h_layout.addWidget(self.btn_stop_batch)
        
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Файл", "Митозы", "Всего", "Grade"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.cellDoubleClicked.connect(self.on_batch_double_click)
        
        layout.addLayout(h_layout)
        layout.addWidget(self.table)
        
        self.pbar = QProgressBar()
        layout.addWidget(self.pbar)
        
        self.batch_files = [] 

    def select_batch_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка")
        if folder:
            self.batch_files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tif'))]
            if self.batch_files:
                self.btn_start_batch.setEnabled(True)
                self.table.setRowCount(0)
                QMessageBox.information(self, "Info", f"Найдено {len(self.batch_files)} изображений.")

    def start_batch(self):
        if not self.batch_files: return
        default_name = f"Report_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.csv"
        save_path, _ = QFileDialog.getSaveFileName(self, "Сохранить отчет", default_name, "CSV Files (*.csv)")
        
        if not save_path: return

        self.btn_start_batch.setEnabled(False)
        self.btn_stop_batch.setEnabled(True)
        self.table.setRowCount(0)
        self.pbar.setValue(0)
        
        self.worker = BatchProcessThread(self.batch_files, self.model, save_path)
        self.worker.progress_signal.connect(self.pbar.setValue)
        self.worker.log_signal.connect(self.add_table_row)
        self.worker.finished_signal.connect(self.batch_finished)
        self.worker.start()

    def stop_batch(self):
        if self.worker:
            self.worker.stop()
            self.btn_stop_batch.setEnabled(False)

    def add_table_row(self, filename, mit, tot, grade):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(filename))
        self.table.setItem(row, 1, QTableWidgetItem(str(mit)))
        self.table.setItem(row, 2, QTableWidgetItem(str(tot)))
        self.table.setItem(row, 3, QTableWidgetItem(grade))

    def batch_finished(self, path, sum_mit, sum_cells, processed_count, total_files):
        self.btn_start_batch.setEnabled(True)
        self.btn_stop_batch.setEnabled(False)
        if "Ошибка" in path:
            QMessageBox.critical(self, "Error", path)
        else:
            QMessageBox.information(self, "Success", f"Отчет сохранен:\n{path}")
            summary = f"Обработано {processed_count} из {total_files} файлов."
            self.add_to_history("Batch", f"Folder ({total_files})", summary, path)

    def on_batch_double_click(self, row, column):
        if row < len(self.batch_files):
            file_path = self.batch_files[row]
            if os.path.exists(file_path):
                self.tabs.setCurrentIndex(0)
                self.load_image_from_path(file_path)
                self.run_single_analysis(save_to_history=False)
            else:
                QMessageBox.warning(self, "Error", "Файл не найден")

    def init_history_tab(self):
        layout = QVBoxLayout(self.tab_history)
        top_panel = QHBoxLayout()
        lbl_title = QLabel("История операций")
        lbl_title.setFont(QFont("Arial", 12, QFont.Bold))
        btn_clear = QPushButton("Очистить")
        btn_clear.clicked.connect(self.clear_history)
        btn_clear.setToolTip("Удалить все записи из журнала.") 

        top_panel.addWidget(lbl_title)
        top_panel.addStretch()
        top_panel.addWidget(btn_clear)

        self.hist_table = QTableWidget()
        self.hist_table.setColumnCount(4)
        self.hist_table.setHorizontalHeaderLabels(["Дата", "Тип", "Объект", "Результат"])
        self.hist_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.hist_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.hist_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.hist_table.cellDoubleClicked.connect(self.on_history_double_click)
        
        layout.addLayout(top_panel)
        layout.addWidget(self.hist_table)
        self.update_history_table()

    def update_history_table(self):
        self.hist_table.setRowCount(0)
        for row_data in self.history_data:
            row = self.hist_table.rowCount()
            self.hist_table.insertRow(row)
            self.hist_table.setItem(row, 0, QTableWidgetItem(row_data["date"]))
            self.hist_table.setItem(row, 1, QTableWidgetItem(row_data["type"]))
            name_item = QTableWidgetItem(row_data["name"])
            if row_data.get("full_path") != "":
                name_item.setFont(QFont("Arial", 9, QFont.Bold))
            self.hist_table.setItem(row, 2, name_item)
            self.hist_table.setItem(row, 3, QTableWidgetItem(row_data["result"]))

    def on_history_double_click(self, row, column):
        record = self.history_data[row]
        path = record.get("full_path", "")
        
        if not path or not os.path.exists(path):
            QMessageBox.information(self, "Info", "Данные недоступны.")
            return

        if record["type"] == "Single":
            self.tabs.setCurrentIndex(0)
            self.load_image_from_path(path)
            self.run_single_analysis(save_to_history=False)
        elif record["type"] == "Batch":
            self.load_batch_from_csv(path)

    def load_batch_from_csv(self, csv_path):
        try:
            self.batch_files = [] 
            self.table.setRowCount(0)
            
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader, None) 
                
                for row_data in reader:
                    if len(row_data) >= 5:
                        filename = row_data[0]
                        mit = row_data[1]
                        tot = row_data[2]
                        grade = row_data[3]
                        full_path = row_data[4]
                        
                        self.batch_files.append(full_path)
                        self.add_table_row(filename, mit, tot, grade)
            
            self.tabs.setCurrentIndex(1)
            QMessageBox.information(self, "Success", "Результаты восстановлены.")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Read error: {e}")

    def clear_history(self):
        reply = QMessageBox.question(self, 'Confirm', "Удалить историю?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.history_data = []
            self.save_history()

    def init_about_tab(self):
        layout = QVBoxLayout(self.tab_about)
        
        info_text = """
        <h2 style='color: #333;'>Mitosis Detection System</h2>
        <p style='font-size: 14px;'>Версия 1.0</p>
        <p style='font-size: 14px;'>Разработано в рамках дипломной работы.</p>
        <br>
        <p style='font-size: 14px;'>Автор: Пайзиев Игорь</p>
        <p style='font-size: 14px;'>ВУЗ: ТУИТ</p>
        <p style='font-size: 14px;'>Год: 2027</p>
        """
        
        lbl_info = QLabel(info_text)
        lbl_info.setAlignment(Qt.AlignCenter)
        lbl_info.setOpenExternalLinks(False)
        
        layout.addStretch()
        layout.addWidget(lbl_info)
        layout.addStretch()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    app.setStyleSheet("""
        QToolTip {
            background-color: #f0f0f0;
            color: #000000;
            border: 1px solid #888888;
            font-size: 12px;
        }
    """)
    
    window = MitosisApp()
    window.show()
    sys.exit(app.exec_())