"""Pengujian antarmuka multipage Streamlit memakai AppTest pada seluruh 4 halaman."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ENTRYPOINT = str(Path(__file__).resolve().parent.parent / "FP-DM-E-02-KODEPROGRAM-2.py")


class TestStreamlitApp(unittest.TestCase):
    """Memastikan seluruh halaman dan interaksi widget berjalan tanpa error."""

    def test_overview_page_and_filters(self) -> None:
        at = AppTest.from_file(ENTRYPOINT, default_timeout=25).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.info)
        self.assertEqual(len(at.metric), 4)
        self.assertEqual(at.metric[0].value, "437")
        self.assertGreaterEqual(len(at.echarts_chart), 5)

        # Toggle anomali peta ke False
        at.toggle(key="ov_hide_anom").set_value(False).run()
        self.assertFalse(at.exception)

        # Filter kota Yogyakarta saja via query-params-bound pills
        at.pills(key="ov_cities").set_value(["Yogyakarta"]).run()
        self.assertFalse(at.exception)
        self.assertNotEqual(at.metric[0].value, "437")

        # Klik Reset filter
        reset_btns = [b for b in at.button if "Reset filter" in b.label]
        self.assertEqual(len(reset_btns), 1)
        reset_btns[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "437")

    def test_methodology_page(self) -> None:
        at = AppTest.from_file(ENTRYPOINT, default_timeout=25).run()
        at.switch_page("app_pages/methodology.py").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 4)
        self.assertEqual(len(at.echarts_chart), 1)
        self.assertEqual(len(at.dataframe), 2)

    def test_evaluation_page_fragments(self) -> None:
        at = AppTest.from_file(ENTRYPOINT, default_timeout=25).run()
        at.switch_page("app_pages/evaluation.py").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 8)  # 4 KPI atas + 4 metrik threshold

        # Ganti model confusion matrix
        at.selectbox(key="ev_cm_model").select("KNN (k=3, StandardScaler)").run()
        self.assertFalse(at.exception)

        # Ubah kurva tuning ke KNN
        at.segmented_control(key="ev_tune_algo").set_value("KNN (nilai k & scaler)").run()
        self.assertFalse(at.exception)

        # Geser slider threshold ke 0.30 (F1 menjadi 0.5179)
        at.slider(key="ev_thr_slider").set_value(0.30).run()
        self.assertFalse(at.exception)
        f1_metrics = [m for m in at.metric if m.label == "F1-Score"]
        self.assertEqual(f1_metrics[0].value, "0.5179")

        # Buka expander tabel detail CV & max_depth
        at.session_state["ev_exp_tables"] = True
        at.run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.dataframe), 4)

        # Filter kota hidden gems
        at.pills(key="ev_hg_city").set_value(["Bandung"]).run()
        self.assertFalse(at.exception)

    def test_simulator_page_presets_and_submit(self) -> None:
        at = AppTest.from_file(ENTRYPOINT, default_timeout=25).run()
        at.switch_page("app_pages/simulator.py").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 4)

        # Klik preset Unggulan lalu submit
        at.button(key="sim_preset_Museum budaya premium").click().run()
        self.assertFalse(at.exception)
        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success)
        self.assertEqual(len(at.table), 1)
        self.assertEqual(len(at.echarts_chart), 1)

        # Buka expander vektor input
        at.session_state["sim_exp_vec"] = True
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 1)

        # Klik preset Reguler lalu submit
        at.button(key="sim_preset_Taman hiburan menengah").click().run()
        self.assertFalse(at.exception)
        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.info)


if __name__ == "__main__":
    unittest.main()
