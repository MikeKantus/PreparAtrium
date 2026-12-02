"""Loader template builder: operation list, apply, save and load templates.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import copy
import numpy as np
from PySide6.QtWidgets import QTableWidgetItem, QLabel, QPushButton, QVBoxLayout, QFileDialog, QComboBox, QTableWidget, QHeaderView, QAbstractItemView, QMessageBox, QHBoxLayout
from PySide6.QtCore import Qt
from preparatrium.paths import TEMPLATES_DIR
from preparatrium.core.processing.templates import TEMPLATE_OPERATIONS, apply_template, read_template, write_template
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.gui.utils import HelpIcon, get_help_text


class TemplatesPanelMixin:
    """Loader template builder: operation list, apply, save and load templates."""

    def _add_template_operation(self):
            label = self.cb_template_op.currentText()
            op, params = self.template_operations[label]

            # Dynamic parameters
            if op == "zmax":
                params = {"zmax": self.z_grayscale_max_input.text()}
            elif op == "plane_current":
                params = {
                    "order": self.spin_plane_order.value(),
                    "iters": self.spin_plane_iterations.value()
                }
            elif op == "despike":
                params = {
                    "sigma": self.spin_despike_sigma.value(),
                    "neigh": self.spin_despike_neighborhood.value()
                }
            elif op == "smooth":
                params = {
                    "method": self.combo_smooth.currentText(),
                    "sigma": self.spin_smooth_sigma.value(),
                    "size": self.spin_smooth_size.value(),
                    "polyorder": self.spin_smooth_order.value()
                }
            else:
                params = dict(params)

            self.current_template.append((op, params))
            self._refresh_template_table()

    def _refresh_template_table(self):
        self.template_table.setRowCount(len(self.current_template))
        for i, (op, params) in enumerate(self.current_template):
            self.template_table.setItem(i, 0, QTableWidgetItem(op))
            self.template_table.setItem(i, 1, QTableWidgetItem(str(params)))

    def _apply_template(self, template):
        current = {
            "despike_sigma": self.spin_despike_sigma.value(),
            "despike_neighborhood": self.spin_despike_neighborhood.value(),
            "smooth_method": self.combo_smooth.currentText(),
            "smooth_sigma": self.spin_smooth_sigma.value(),
            "smooth_size": self.spin_smooth_size.value(),
            "smooth_order": self.spin_smooth_order.value(),
            "plane_order": self.spin_plane_order.value(),
            "plane_iterations": self.spin_plane_iterations.value(),
            "zmax_text": self.z_grayscale_max_input.text(),
        }
        stack = apply_template(self.current_stack.copy(), template, current, self.advanced_flatten,
                               self._segment_frame, self.fft_clean, self.status_label.setText)

        self.processed_stack = stack.astype(np.float32)
        name = getattr(self, "current_template_name", None) or "unnamed"
        self._pending_history = [f"Template '{name}' applied"]
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        self.status_label.setText("Template applied.")

    def _delete_template_operation(self):
        row = self.template_table.currentRow()
        if row < 0:
            self.status_label.setText("No operation selected.")
            return

        del self.current_template[row]
        self._refresh_template_table()
        self.status_label.setText("Operation removed.")

    def _apply_current_template(self):
        if not self.current_template:
            self.status_label.setText("No template defined.")
            return

        self._apply_template(self.current_template)

    def _on_template_clicked(self, item):
        name = item.text()
        template = self.meta.get("processing_templates", {}).get(name)
        if template:
            self._apply_template(template)

    def _templates_dir(self):
        path = TEMPLATES_DIR
        os.makedirs(path, exist_ok=True)
        return path

    def _save_current_template(self):
        if not self.current_template:
            self.status_label.setText("No template to save.")
            return

        path, _ = save_dialog(
            self,
            "afm_save_template",
            "Save template",
            os.path.join(self._templates_dir(), "template.json"),
            "JSON Files (*.json)"
        )
        if not path:
            return

        write_template(path, self.current_template)

        self.status_label.setText(f"Template saved to {path}")

    def _load_template(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load processing template",
            self._templates_dir(),
            "Template files (*.json);;All files (*)"
        )
        if not path:
            return

        try:
            template = read_template(path)
        except Exception as e:
            QMessageBox.warning(self, "MoviTrack", f"Could not load template:\n{e}")
            return

        if not isinstance(template, list):
            QMessageBox.warning(self, "MoviTrack", "Invalid template format.")
            return

        name = os.path.basename(path)
        self.meta.setdefault("processing_templates", {})[name] = template

        if not self.list_templates.findItems(name, Qt.MatchExactly):
            self.list_templates.addItem(name)

        self.current_template = template
        self.current_template_name = name
        self._refresh_template_table()

        self.status_label.setText(f"Template '{name}' loaded.")

    def _build_template_panel(self):
        # -------------------------------
        # Template Builder Panel
        # -------------------------------

        self.template_operations = copy.deepcopy(TEMPLATE_OPERATIONS)

        self.current_template = []

        self.cb_template_op = QComboBox()
        self.cb_template_op.addItems(self.template_operations.keys())

        self.btn_add_template_op = QPushButton("Add operation")
        self.btn_add_template_op.clicked.connect(self._add_template_operation)

        self.template_table = QTableWidget(0, 2)
        self.template_table.setHorizontalHeaderLabels(["Operation", "Parameters"])
        self.template_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.template_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.template_table.setEditTriggers(QAbstractItemView.NoEditTriggers)


        self.btn_apply_template = QPushButton("Apply template")
        self.btn_apply_template.clicked.connect(self._apply_current_template)
        self.btn_delete_template_op = QPushButton("Delete selected")
        self.btn_delete_template_op.clicked.connect(self._delete_template_operation)
        
        self.btn_save_template = QPushButton("Save template")
        self.btn_save_template.clicked.connect(self._save_current_template)

        template_col = QVBoxLayout()
        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("Template builder"))
        title_row.addWidget(HelpIcon(get_help_text("template_builder")))
        title_row.addStretch()
        template_col.addLayout(title_row)
        template_col.addWidget(self.cb_template_op)
        template_col.addWidget(self.btn_add_template_op)
        template_col.addWidget(self.btn_delete_template_op)
        template_col.addWidget(self.template_table)
        template_col.addWidget(self.btn_load_template)
        template_col.addWidget(self.btn_apply_template)
        template_col.addWidget(self.btn_save_template)
        return template_col
