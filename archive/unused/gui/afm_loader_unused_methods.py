"""Methods of AFMLoaderWidget (gui/afm_loader.py) that were never called, and the unused
module function normalize_meta_with_aliases. Archived during the reorganization; not imported."""


def normalize_meta_with_aliases(meta, aliases):
    normalized = {}
    for key, alias_list in aliases.items():
        for alias in alias_list:
            if alias in meta:
                normalized[key] = meta[alias]
                break
    return normalized


class AFMLoaderWidgetUnusedMethods:
    def _is_metadata_frame(self, frame):
        # If the first bytes are ASCII → it's metadata
        flat = frame.ravel()
        return all(32 <= v <= 126 for v in flat[:20])

    def _parse_metadata_frame(self, frame):
        flat = frame.ravel()

        # Read until finding a byte 0 (end of JSON)
        end = np.where(flat == 0)[0]
        if len(end) > 0:
            end = end[0]
        else:
            end = len(flat)

        meta_bytes = bytes(flat[:end])
        try:
            meta_json = meta_bytes.decode("utf-8")
            return json.loads(meta_json)
        except:
            return {}

    def build_stack_from_tiffs(self, selected_tiffs):
        frames = []
        metas = []

        for tiff_path in selected_tiffs:
            frame, meta = self.load_tiff_with_metadata(tiff_path)
            frames.append(frame)
            metas.append(meta)

        stack = np.stack(frames)
        return stack, metas

    def update_metadata_json(self, path, extra_meta, read_metadata_func):
        base = os.path.splitext(path)[0]
        frame_json = base + ".json"
        global_json = base.split("_frame")[0] + ".json"

        # 1) Read COMPLETE metadata from the original file (ASD/JPK)
        # Always read the original global JSON from the ASD
        if os.path.exists(global_json):
            with open(global_json, "r") as f:
                original_meta = json.load(f)
        else:
            original_meta = {}
        # 2) Merge complete metadata + per-frame metadata
        merged = {**original_meta, **extra_meta}

        # 3) Save per-frame JSON with ALL metadata
        with open(frame_json, "w") as f:
            json.dump(merged, f, indent=4)

        # 4) Keep global JSON intact (do not touch it)
        return merged

    def _make_metadata_frame(self, height, width):
        meta_json = json.dumps(self.meta)
        meta_bytes = meta_json.encode("utf-8")

        frame = np.zeros((height, width), dtype=np.uint8)

        # Write bytes in the first pixels
        flat = frame.ravel()
        for i, b in enumerate(meta_bytes):
            if i < flat.size:
                flat[i] = b

        return frame

    def _make_thumbnail(self, frame, thumb_w=260, thumb_h=260):
        """
        Create a safe thumbnail from any type of frame.
        Uses frame_to_qimage_safe to normalize and copy data.
        """
        try:
            # Ensure we work with a copy and manageable type
            img = np.asarray(frame)
            qimg = frame_to_qimage_safe(img)
            pix = QPixmap.fromImage(qimg)
            pix = pix.scaled(thumb_w, thumb_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            return pix
        except Exception:
            return QPixmap(thumb_w, thumb_h)

    def _after_basic_filters(self, basic_stack):
        if basic_stack is None or not isinstance(basic_stack, np.ndarray):
            self.status_label.setText("Basic filter error: invalid stack")
            return

        self.processed_stack = basic_stack
        self.current_frame = 0
        self.update_preview()
        self.populate_list()

    def _on_processing_finished(self, stack):
        self.processed_stack = stack
        self.progress.setVisible(False)
        self.populate_list()
        self.update_preview()
        #self.update_histogram()
        self.update_metadata_panel()
        self.status_label.setText("Filters applied")

    def populate_list(self):
        self.list_files.clearSelection()
        if self.original_stack is None:
            return
        n = len(self.original_stack)
        self.spin_frame.setMaximum(max(0, n - 1))
        self.slider_time.setMaximum(max(0, n - 1))
        self.current_frame = 0
