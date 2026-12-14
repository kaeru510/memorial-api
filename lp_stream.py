"""
lp_stream.py - LivePortrait を読み込んだままにして、待機ループを1コマずつ描く（Colab で動く。2026-12-14）

今までは inference.py を別のプログラムとして呼び、32秒ぶん（約850コマ）を描き終えてから MP4 で受け取っていた。
写真が元のときは、各コマは「1コマ目（余白の先頭）とそのコマの動き」だけで決まり、前後のコマをならす処理もない
（LivePortraitPipeline.execute の source=画像・driving=テンプレートの分岐）。なので1コマずつ、好きな順番で描ける。
描き方は execute と同じ（相対モーション・crop・expression-friendly・stitching・貼り戻し）。

  s = Streamer(LIVEPORTRAIT_DIR)
  s.set_source("face.jpg")
  s.add_loop("idle", template_dct)       # procedural_motion の dict（余白込み）
  frame_bgr = s.render("idle", k)        # k は余白を除いたループ内のコマ番号
"""
import os
import sys
import time

import cv2
import numpy as np
import torch


class Streamer:
    def __init__(self, lp_dir, eye_retargeting=False, pad=25):
        if lp_dir not in sys.path:
            sys.path.insert(0, lp_dir)
        cwd = os.getcwd()
        os.chdir(lp_dir)  # 重みのパスが LivePortrait のフォルダからの相対
        try:
            from src.config.argument_config import ArgumentConfig
            from src.config.inference_config import InferenceConfig
            from src.config.crop_config import CropConfig
            from src.live_portrait_pipeline import LivePortraitPipeline

            def partial_fields(cls, kw):
                return cls(**{k: v for k, v in kw.items() if hasattr(cls, k)})

            args = ArgumentConfig()
            args.flag_relative_motion = True
            args.flag_do_crop = True
            args.driving_option = "expression-friendly"
            args.flag_eye_retargeting = bool(eye_retargeting)
            if not torch.cuda.is_available():
                args.flag_force_cpu = True
            self.inf_cfg = partial_fields(InferenceConfig, args.__dict__)
            self.crop_cfg = partial_fields(CropConfig, args.__dict__)
            self.pipe = LivePortraitPipeline(inference_cfg=self.inf_cfg, crop_cfg=self.crop_cfg)
        finally:
            os.chdir(cwd)
        self.w = self.pipe.live_portrait_wrapper
        self.device = self.w.device
        self.pad = pad
        self.loops = {}
        self.src = None

    @torch.no_grad()
    def set_source(self, img_path):
        from src.utils.io import load_image_rgb, resize_to_limit
        from src.utils.camera import get_rotation_matrix
        from src.utils.crop import prepare_paste_back
        cfg = self.inf_cfg
        img = resize_to_limit(load_image_rgb(img_path), cfg.source_max_dim, cfg.source_division)
        crop_info = self.pipe.cropper.crop_source_image(img, self.crop_cfg)
        if crop_info is None:
            raise RuntimeError("写真から顔が見つかりませんでした")
        source_lmk = crop_info["lmk_crop"]
        I_s = self.w.prepare_source(crop_info["img_crop_256x256"])
        x_s_info = self.w.get_kp_info(I_s)
        s = dict(img=img, crop_info=crop_info, source_lmk=source_lmk, x_s_info=x_s_info, x_c_s=x_s_info["kp"],
                 R_s=get_rotation_matrix(x_s_info["pitch"], x_s_info["yaw"], x_s_info["roll"]),
                 f_s=self.w.extract_feature_3d(I_s), x_s=self.w.transform_keypoint(x_s_info), lip_delta=None)
        if cfg.flag_normalize_lip and source_lmk is not None:
            r = self.w.calc_combined_lip_ratio([0.], source_lmk)
            if r[0][0] >= cfg.lip_normalize_threshold:
                s["lip_delta"] = self.w.retarget_lip(s["x_s"], r)
        s["mask"] = prepare_paste_back(cfg.mask_crop, crop_info["M_c2o"], dsize=(img.shape[1], img.shape[0]))
        self.src = s
        self.loops = {}  # 前の顔の基準（1コマ目の結果）は使えない

    def add_loop(self, name, template_dct):
        """余白込みのテンプレート。余白の先頭（テンプレートの0コマ目）が相対モーションの基準"""
        from src.utils.helper import dct2device
        self.loops[name] = {"tpl": template_dct, "d0": dct2device(template_dct["motion"][0], self.device), "x_d_0_new": None}

    def n_frames(self, name):
        return self.loops[name]["tpl"]["n_frames"] - 2 * self.pad

    @torch.no_grad()
    def _kp(self, name, i):
        """テンプレートの i コマ目（余白込み）の、stitching 後の目標キーポイント"""
        from src.utils.helper import dct2device, calc_motion_multiplier
        cfg, s, L = self.inf_cfg, self.src, self.loops[name]
        d = dct2device(L["tpl"]["motion"][i], self.device)
        d0 = L["d0"]
        R_d_i = d["R"] if "R" in d else d["R_d"]
        R_d_0 = d0["R"] if "R" in d0 else d0["R_d"]
        xs = s["x_s_info"]
        R_new = (R_d_i @ R_d_0.permute(0, 2, 1)) @ s["R_s"]
        delta_new = xs["exp"] + (d["exp"] - d0["exp"])
        scale_new = xs["scale"] * (d["scale"] / d0["scale"])
        t_new = xs["t"] + (d["t"] - d0["t"])
        t_new[..., 2].fill_(0)
        x_new = scale_new * (s["x_c_s"] @ R_new + delta_new) + t_new
        if cfg.driving_option == "expression-friendly":
            if L["x_d_0_new"] is None:
                if i != 0:
                    self._kp(name, 0)  # 基準（0コマ目）を先に作る
                else:
                    L["x_d_0_new"] = x_new
                    L["mult"] = calc_motion_multiplier(s["x_s"], x_new)
            x_new = (x_new - L["x_d_0_new"]) * L["mult"] + s["x_s"]
        if cfg.flag_stitching and not cfg.flag_eye_retargeting and not cfg.flag_lip_retargeting:
            x_new = self.w.stitching(s["x_s"], x_new)
            if cfg.flag_normalize_lip and s["lip_delta"] is not None:
                x_new = x_new + s["lip_delta"]
        else:  # 目の調整を使うとき（execute の Algorithm 1 の3つ目の分岐）
            eyes_delta = None
            if cfg.flag_eye_retargeting and s["source_lmk"] is not None:
                r = self.w.calc_combined_eye_ratio(L["tpl"]["c_eyes_lst"][i], s["source_lmk"])
                eyes_delta = self.w.retarget_eye(s["x_s"], r)
            x_new = s["x_s"] + (eyes_delta if eyes_delta is not None else 0)
            if cfg.flag_stitching:
                x_new = self.w.stitching(s["x_s"], x_new)
        return s["x_s"] + (x_new - s["x_s"]) * cfg.driving_multiplier

    @torch.no_grad()
    def render(self, name, k):
        """ループ内の k コマ目（余白を除いた番号）を描き、貼り戻した BGR 画像を返す"""
        from src.utils.crop import paste_back
        s = self.src
        x = self._kp(name, k + self.pad)
        out = self.w.warp_decode(s["f_s"], s["x_s"], x)
        I_p = self.w.parse_output(out["out"])[0]
        img = paste_back(I_p, s["crop_info"]["M_c2o"], s["img"], s["mask"])
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def make_template(duration, pad, expression=None, eye_open=1.0, settings=None):
    """colab_server.render_idle_loop_frames と同じ設定のテンプレート（dict）を作る"""
    import pickle
    import tempfile
    from procedural_motion import save_procedural_motion_template
    settings = settings or {}
    use_retarget = bool(settings.get("eye_retargeting"))
    p = os.path.join(tempfile.gettempdir(), f"lp_stream_{os.getpid()}_{time.time_ns()}.pkl")
    save_procedural_motion_template(p, motion_type="idle", duration_sec=duration, fps=25, wrap_pad_frames=pad,
                                    expression=expression, eye_open=eye_open,
                                    blink_eyes=None if use_retarget else settings.get("blink_eyes", -20.0))
    with open(p, "rb") as f:
        d = pickle.load(f)
    os.remove(p)
    return d
