import torch
import numpy as np
from demo.solution_rl import AlgSolution as RLSolution

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False


class AlgSolution:
    def __init__(self):
        self.rl = RLSolution()

        self.step = 0
        self.state = "SEARCH_ROTATE"
        self.state_step = 0
        self.search_round = 0

        self.cmd = [0.0, 0.0, 0.0]
        self.printed = False

        # 搜索参数
        self.search_steps = 450       # 原地旋转搜索约 9 秒
        self.forward_steps = 120      # 盲目前进约 2.4 秒

        self.search_yaw = 0.12
        self.blind_vx = 0.10

        # 对准 / 靠近参数
        self.align_deadband = 45.0
        self.align_big_error = 90.0
        self.stop_depth = 1.0
        self.last_seen_step = -999
        self.lost_grace_steps = 40
        self.align_timeout = 160

    def detect_yellow(self, obs):
        rgb = obs["image"]["head_rgb"][0].detach().cpu().numpy()
        depth = obs["image"]["head_depth"][0].detach().cpu().numpy().squeeze()

        rgb = np.asarray(rgb)

        # 兼容 float 0~1、float 0~255、uint8 0~255
        if rgb.dtype != np.uint8:
            if np.nanmax(rgb) <= 1.5:
                rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            else:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        r = rgb[:, :, 0].astype(np.int16)
        g = rgb[:, :, 1].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)

        # 宽松黄色检测：
        # 黄色通常表现为 R/G 较高，B 较低
        score = np.minimum(r, g) - b

        mask1 = (
            (r > 90) &
            (g > 75) &
            (b < 170) &
            ((r - b) > 30) &
            ((g - b) > 20)
        )

        mask2 = (
            (r > 60) &
            (g > 55) &
            (b < 210) &
            (score > 15)
        )

        # 归一化颜色比例，避免光照影响
        total = r + g + b + 1
        rn = r / total
        gn = g / total
        bn = b / total

        mask3 = (
            (r > 50) &
            (g > 45) &
            (rn > 0.34) &
            (gn > 0.28) &
            (bn < 0.30)
        )

        mask = (mask1 | mask2 | mask3).astype(np.uint8)

        if HAS_CV2:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

            best = None
            for label in range(1, num_labels):
                area = int(stats[label, cv2.CC_STAT_AREA])
                if area < 8:
                    continue

                x = int(stats[label, cv2.CC_STAT_LEFT])
                y = int(stats[label, cv2.CC_STAT_TOP])
                w = int(stats[label, cv2.CC_STAT_WIDTH])
                h = int(stats[label, cv2.CC_STAT_HEIGHT])
                cx, cy = centroids[label]

                # 选择最大黄色块
                if best is None or area > best["pixels"]:
                    best = {
                        "pixels": area,
                        "center": (float(cx), float(cy)),
                        "bbox": (x, y, x + w - 1, y + h - 1),
                    }

            if best is None:
                return None

            cx, cy = best["center"]

        else:
            ys, xs = np.where(mask > 0)

            if len(xs) < 8:
                return None

            # 如果噪声太多，只保留最黄的一部分
            if len(xs) > 5000:
                scores = score[ys, xs]
                th = np.percentile(scores, 85)
                keep = scores >= th
                xs = xs[keep]
                ys = ys[keep]

            if len(xs) < 8:
                return None

            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            best = {
                "pixels": int(len(xs)),
                "center": (cx, cy),
                "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            }

        x_error = cx - 320.0

        x = int(round(cx))
        y = int(round(cy))
        patch = depth[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
        valid = patch[np.isfinite(patch)]
        d = float(np.median(valid)) if valid.size > 0 else float("nan")

        best["x_error"] = x_error
        best["depth"] = d
        return best

    def set_state(self, new_state):
        if self.state != new_state:
            print(f"[STATE] {self.state} -> {new_state} at step={self.step}")
            self.state = new_state
            self.state_step = 0

    def compute_cmd(self, det):
        if det is not None:
            self.last_seen_step = self.step

        recently_seen = (self.step - self.last_seen_step) <= self.lost_grace_steps

        # 1. 原地扫描
        if self.state == "SEARCH_ROTATE":
            if det is not None:
                self.set_state("ALIGN_X")
                return self.compute_cmd(det)

            if self.state_step > self.search_steps:
                self.set_state("BLIND_FORWARD")
                return [self.blind_vx, 0.0, 0.0], "BLIND_FORWARD"

            direction = 1.0 if (self.search_round % 2 == 0) else -1.0
            return [0.0, 0.0, self.search_yaw * direction], "SEARCH_ROTATE"

        # 2. 盲目前进换视野
        if self.state == "BLIND_FORWARD":
            if det is not None:
                self.set_state("ALIGN_X")
                return self.compute_cmd(det)

            if self.state_step > self.forward_steps:
                self.search_round += 1
                self.set_state("SEARCH_ROTATE")
                direction = 1.0 if (self.search_round % 2 == 0) else -1.0
                return [0.0, 0.0, self.search_yaw * direction], "SEARCH_ROTATE"

            return [self.blind_vx, 0.0, 0.0], "BLIND_FORWARD"

        # 3. 水平方向对准
        if self.state == "ALIGN_X":
            if det is None:
                if recently_seen:
                    return self.cmd, "ALIGN_KEEP_LAST"
                self.set_state("SEARCH_ROTATE")
                return [0.0, 0.0, self.search_yaw], "SEARCH_ROTATE"

            cx, cy = det["center"]
            x_error = det["x_error"]

            # 如果只看到图像顶部一小条黄色，x_error 不可靠：
            # 不要猛转，先慢速前进，让物体进入画面更多区域。
            if cy < 20:
                yaw = 0.0004 * x_error
                yaw = max(min(yaw, 0.04), -0.04)
                return [0.04, 0.0, yaw], "TOP_EDGE_FORWARD"

            yaw = 0.0010 * x_error
            yaw = max(min(yaw, 0.08), -0.08)

            # 如果长时间对不准，不要原地死转，前进一点换视角
            if self.state_step > self.align_timeout:
                self.set_state("BLIND_FORWARD")
                return [0.06, 0.0, 0.0], "ALIGN_TIMEOUT_FORWARD"

            if abs(x_error) < self.align_deadband:
                self.set_state("APPROACH")
                return self.compute_cmd(det)

            return [0.0, 0.0, yaw], "ALIGN_X"

        # 4. 慢速靠近
        if self.state == "APPROACH":
            if det is None:
                if recently_seen:
                    return self.cmd, "APPROACH_KEEP_LAST"
                self.set_state("SEARCH_ROTATE")
                return [0.0, 0.0, self.search_yaw], "SEARCH_ROTATE"

            cx, cy = det["center"]
            x_error = det["x_error"]
            depth = det["depth"]

            yaw = 0.0008 * x_error
            yaw = max(min(yaw, 0.05), -0.05)

            # 偏太多则回到对准
            if abs(x_error) > self.align_big_error:
                self.set_state("ALIGN_X")
                return [0.0, 0.0, yaw], "ALIGN_X"

            if np.isfinite(depth):
                if depth <= self.stop_depth:
                    self.set_state("STOP_NEAR_OBJECT")
                    return [0.0, 0.0, 0.0], "STOP_NEAR_OBJECT"

                if depth > 1.6:
                    return [0.05, 0.0, yaw], "APPROACH_FAST"
                else:
                    return [0.025, 0.0, yaw], "APPROACH_SLOW"

            return [0.035, 0.0, yaw], "APPROACH_DEPTH_UNKNOWN"

        # 5. 靠近后停止
        if self.state == "STOP_NEAR_OBJECT":
            return [0.0, 0.0, 0.0], "STOP_NEAR_OBJECT"

        return [0.0, 0.0, 0.0], "UNKNOWN"

    def predicts(self, obs, current_score):
        if not self.printed:
            print("\n========== SEARCH MOVE V1 ==========")
            print("Search rotate -> blind forward -> align x -> approach.")
            print("Only use visible yellow x-center. Do not require full object view.")
            print("No arm action yet.")
            print("====================================\n")
            self.printed = True

        if self.step % 5 == 0:
            det = self.detect_yellow(obs)
            self.cmd, mode = self.compute_cmd(det)

            if self.step % 25 == 0:
                print(
                    f"\n[SEARCH_MOVE] step={self.step}, "
                    f"state={self.state}, state_step={self.state_step}, "
                    f"score={current_score}, mode={mode}"
                )

                if det is None:
                    print("yellow not detected")
                else:
                    cx, cy = det["center"]
                    print(
                        f"pixels={det['pixels']}, "
                        f"center=({cx:.1f},{cy:.1f}), "
                        f"x_error={det['x_error']:.1f}, "
                        f"depth={det['depth']:.3f}, "
                        f"bbox={det.get('bbox')}"
                    )

                print(f"cmd={self.cmd}")

        self.rl.fixed_velocity_commands = torch.tensor(
            [self.cmd],
            dtype=torch.float32,
            device=self.rl.device,
        )

        self.step += 1
        self.state_step += 1

        return self.rl.predicts(obs, current_score)
