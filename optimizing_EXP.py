import os
import csv

import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

import torch
import lpips


# ============================================================
# 1. 実験条件
# ============================================================

# お手本画像A
IMAGE_A_PATH = "images_a_b\A.png"

# 明るさが少し異なる画像B
IMAGE_B_PATH = "images_a_b\B.png"

# 結果を保存するフォルダ
OUTPUT_DIR = "exposure_optimization_result"


# ------------------------------------------------------------
# Bに掛ける倍率kの探索範囲
# ------------------------------------------------------------
# 例：
#   k = 0.5  -> Bを半分の明るさにする
#   k = 1.0  -> Bをそのまま使う
#   k = 1.2  -> Bを1.2倍明るくする
#   k = 1.5  -> Bを1.5倍明るくする
#   k = 2.0  -> Bを2.0倍明るくする
#
# まずは0.5～2.0を0.01刻みで探索する。
# 必要に応じて変更してください。

K_MIN = 0.5
K_MAX = 2.0
K_STEP = 0.01


# LPIPSのネットワーク
#
# "alex" は比較的軽量で高速。
# "vgg" に変更することもできる。
LPIPS_NET = "alex"


# ============================================================
# 2. 画像読み込み関数
# ============================================================

def load_image(path):
    """
    画像を読み込み、0～1のfloat32画像に変換する。

    cv2.IMREAD_UNCHANGEDを使うことで、
    8bit PNGだけでなく16bit PNGもできるだけそのまま読み込む。

    戻り値：
        image : RGB画像、float32、値域0～1
    """

    # --------------------------------------------------------
    # 画像をビット深度を維持したまま読み込む
    # --------------------------------------------------------
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise FileNotFoundError(
            f"画像を読み込めませんでした: {path}"
        )

    print(f"\n読み込み: {path}")
    print(f"  shape = {image.shape}")
    print(f"  dtype = {image.dtype}")
    print(f"  min   = {image.min()}")
    print(f"  max   = {image.max()}")

    # --------------------------------------------------------
    # グレースケールの場合
    #
    # LPIPSは基本的にRGB画像を入力するので、
    # 1ch画像の場合は3chに複製する。
    # --------------------------------------------------------
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)

    # --------------------------------------------------------
    # OpenCVではカラー画像はBGR順。
    # matplotlibやLPIPSではRGBとして扱いたいのでRGBに変換。
    # --------------------------------------------------------
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # --------------------------------------------------------
    # 4ch（BGRA）の場合はAlphaを除いてRGBへ変換
    # --------------------------------------------------------
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

    else:
        raise ValueError(
            f"対応していない画像形式です: shape={image.shape}"
        )

    # --------------------------------------------------------
    # 画像を0～1に正規化
    # --------------------------------------------------------

    if image.dtype == np.uint8:

        # 8bit画像
        # 0～255 → 0～1
        image = image.astype(np.float32) / 255.0

    elif image.dtype == np.uint16:

        # 16bit画像
        # 0～65535 → 0～1
        image = image.astype(np.float32) / 65535.0

    else:

        # すでにfloat形式の場合
        image = image.astype(np.float32)

        # 値が1を超えている場合は最大値で正規化する。
        if image.max() > 1.0:
            image = image / image.max()

    return image


# ============================================================
# 3. 画像Bに倍率kを掛ける関数
# ============================================================

def apply_scale(image, k):
    """
    画像Bに倍率kを掛ける。

    B_k = k * B

    ただし、画素値が1を超えた場合は1にクリッピングする。

    これは、
        0以下   → 0
        1以上   → 1
    に制限する操作。

    Parameters
    ----------
    image : ndarray
        0～1の画像

    k : float
        明るさ倍率

    Returns
    -------
    scaled_image : ndarray
        倍率変更後の画像
    """

    scaled_image = image * k

    # 0～1の範囲に制限する
    scaled_image = np.clip(scaled_image, 0.0, 1.0)

    return scaled_image


# ============================================================
# 4. LPIPS用の変換
# ============================================================

def numpy_to_lpips_tensor(image):
    """
    NumPy画像をLPIPS用PyTorch Tensorへ変換する。

    入力：
        shape = (H, W, 3)
        値域  = 0～1

    LPIPS入力：
        shape = (1, 3, H, W)
        値域  = -1～1
    """

    # --------------------------------------------------------
    # HWC
    # ↓
    # CHW
    # --------------------------------------------------------
    tensor = torch.from_numpy(
        image.transpose(2, 0, 1)
    ).float()

    # バッチ次元を追加
    #
    # (3, H, W)
    # ↓
    # (1, 3, H, W)
    tensor = tensor.unsqueeze(0)

    # --------------------------------------------------------
    # 0～1
    # ↓
    # -1～1
    #
    # LPIPSでは基本的に-1～1を使用する。
    # --------------------------------------------------------
    tensor = tensor * 2.0 - 1.0

    return tensor


# ============================================================
# 5. 各評価指標を計算する関数
# ============================================================

def calculate_metrics(image_a, image_b, lpips_model):
    """
    画像Aと画像Bの

        MSE
        PSNR
        SSIM
        LPIPS

    を計算する。
    """

    # --------------------------------------------------------
    # MSE
    #
    # 小さいほど良い
    # --------------------------------------------------------
    mse = mean_squared_error(image_a, image_b)

    # --------------------------------------------------------
    # PSNR
    #
    # 大きいほど良い
    #
    # 画像を0～1にしているので、
    # data_range=1.0 とする。
    # --------------------------------------------------------
    psnr = peak_signal_noise_ratio(
        image_a,
        image_b,
        data_range=1.0
    )

    # --------------------------------------------------------
    # SSIM
    #
    # 大きいほど良い。
    # 最大値は基本的に1。
    #
    # channel_axis=-1
    # → 最後の次元がRGBチャネルであることを指定。
    # --------------------------------------------------------
    ssim = structural_similarity(
        image_a,
        image_b,
        data_range=1.0,
        channel_axis=-1
    )

    # --------------------------------------------------------
    # LPIPS
    #
    # 小さいほど良い。
    # --------------------------------------------------------

    tensor_a = numpy_to_lpips_tensor(image_a)
    tensor_b = numpy_to_lpips_tensor(image_b)

    # 勾配計算は必要ないのでno_gradを使用
    with torch.no_grad():
        lpips_value = lpips_model(
            tensor_a,
            tensor_b
        ).item()

    return mse, psnr, ssim, lpips_value


# ============================================================
# 6. メイン処理
# ============================================================

def main():

    # --------------------------------------------------------
    # 結果フォルダを作成
    # --------------------------------------------------------
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 画像A、画像Bを読み込む
    # --------------------------------------------------------
    image_a = load_image(IMAGE_A_PATH)
    image_b = load_image(IMAGE_B_PATH)

    # --------------------------------------------------------
    # 画像サイズを確認
    # --------------------------------------------------------
    if image_a.shape != image_b.shape:
        raise ValueError(
            "画像Aと画像Bのサイズが異なります。\n"
            f"A: {image_a.shape}\n"
            f"B: {image_b.shape}"
        )

    print("\n画像サイズ確認OK")
    print(f"shape = {image_a.shape}")

    # ========================================================
    # LPIPSモデルを準備
    # ========================================================

    print("\nLPIPSモデルを読み込みます...")

    lpips_model = lpips.LPIPS(
        net=LPIPS_NET
    )

    # 推論モード
    lpips_model.eval()

    print("LPIPSモデル読み込み完了")

    # ========================================================
    # 最適化前の画像Bを評価
    # ========================================================

    print("\n======================================")
    print("最適化前の画像B")
    print("======================================")

    original_metrics = calculate_metrics(
        image_a,
        image_b,
        lpips_model
    )

    original_mse = original_metrics[0]
    original_psnr = original_metrics[1]
    original_ssim = original_metrics[2]
    original_lpips = original_metrics[3]

    print(f"MSE   = {original_mse:.8f}")
    print(f"PSNR  = {original_psnr:.4f} dB")
    print(f"SSIM  = {original_ssim:.8f}")
    print(f"LPIPS = {original_lpips:.8f}")

    # ========================================================
    # kの候補を作る
    # ========================================================

    # + K_STEP / 2 は、
    # np.arangeの丸め誤差でK_MAXが抜けるのを防ぐため。
    k_values = np.arange(
        K_MIN,
        K_MAX + K_STEP / 2,
        K_STEP
    )

    # 各指標を保存するリスト
    mse_values = []
    psnr_values = []
    ssim_values = []
    lpips_values = []

    print("\n======================================")
    print("倍率kの探索を開始")
    print("======================================")

    # ========================================================
    # 全倍率について評価
    # ========================================================

    for i, k in enumerate(k_values):

        # ----------------------------------------------------
        # Bに倍率kを掛ける
        # ----------------------------------------------------
        image_b_scaled = apply_scale(
            image_b,
            k
        )

        # ----------------------------------------------------
        # 各評価指標を計算
        # ----------------------------------------------------
        mse, psnr, ssim, lpips_value = calculate_metrics(
            image_a,
            image_b_scaled,
            lpips_model
        )

        # 結果を保存
        mse_values.append(mse)
        psnr_values.append(psnr)
        ssim_values.append(ssim)
        lpips_values.append(lpips_value)

        # 10回に1回程度進捗を表示
        if i % 10 == 0:
            print(
                f"k={k:.2f}  "
                f"MSE={mse:.6f}  "
                f"PSNR={psnr:.2f}  "
                f"SSIM={ssim:.5f}  "
                f"LPIPS={lpips_value:.5f}"
            )

    # NumPy配列へ変換
    mse_values = np.array(mse_values)
    psnr_values = np.array(psnr_values)
    ssim_values = np.array(ssim_values)
    lpips_values = np.array(lpips_values)

    # ========================================================
    # それぞれの最適倍率を求める
    # ========================================================

    # MSEは小さいほど良い
    best_mse_index = np.argmin(mse_values)

    # PSNRは大きいほど良い
    best_psnr_index = np.argmax(psnr_values)

    # SSIMは大きいほど良い
    best_ssim_index = np.argmax(ssim_values)

    # LPIPSは小さいほど良い
    best_lpips_index = np.argmin(lpips_values)

    # 各最適倍率
    best_k_mse = k_values[best_mse_index]
    best_k_psnr = k_values[best_psnr_index]
    best_k_ssim = k_values[best_ssim_index]
    best_k_lpips = k_values[best_lpips_index]

    # ========================================================
    # 結果を表示
    # ========================================================

    print("\n")
    print("======================================")
    print("最適倍率")
    print("======================================")

    print(
        f"MSE   最適 k = {best_k_mse:.3f}"
        f"    MSE = {mse_values[best_mse_index]:.8f}"
    )

    print(
        f"PSNR  最適 k = {best_k_psnr:.3f}"
        f"    PSNR = {psnr_values[best_psnr_index]:.4f} dB"
    )

    print(
        f"SSIM  最適 k = {best_k_ssim:.3f}"
        f"    SSIM = {ssim_values[best_ssim_index]:.8f}"
    )

    print(
        f"LPIPS 最適 k = {best_k_lpips:.3f}"
        f"    LPIPS = {lpips_values[best_lpips_index]:.8f}"
    )

    # ========================================================
    # 理論上のMSE最適倍率も計算
    # ========================================================
    #
    # clipを考えない場合、
    #
    #     min ||A - kB||^2
    #
    # の最適解は
    #
    #          Σ A_i B_i
    # k = -----------------
    #          Σ B_i^2
    #
    # で求められる。
    # ========================================================

    denominator = np.sum(image_b * image_b)

    if denominator > 0:

        analytical_k = (
            np.sum(image_a * image_b)
            / denominator
        )

        print("\n======================================")
        print("MSEの解析解")
        print("======================================")

        print(
            f"clipを無視した理論上の最適倍率 k = "
            f"{analytical_k:.6f}"
        )

        print(
            f"Grid Searchによる最適倍率 k = "
            f"{best_k_mse:.6f}"
        )

    else:

        analytical_k = np.nan

        print(
            "\n画像Bがすべて0のため、"
            "MSEの解析解を計算できません。"
        )

    # ========================================================
    # CSVへ結果を保存
    # ========================================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "metrics.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        # ヘッダー
        writer.writerow([
            "k",
            "MSE",
            "PSNR",
            "SSIM",
            "LPIPS"
        ])

        # 各倍率の結果
        for k, mse, psnr, ssim, lpips_value in zip(
            k_values,
            mse_values,
            psnr_values,
            ssim_values,
            lpips_values
        ):
            writer.writerow([
                k,
                mse,
                psnr,
                ssim,
                lpips_value
            ])

    print(f"\nCSV保存: {csv_path}")

    # ========================================================
    # グラフ1：MSE
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values,
        mse_values
    )

    plt.axvline(
        best_k_mse,
        linestyle="--",
        label=f"Best k = {best_k_mse:.3f}"
    )

    plt.xlabel("Scale factor k")
    plt.ylabel("MSE")
    plt.title("MSE vs Scale Factor")
    plt.grid()
    plt.legend()
    plt.tight_layout()

    mse_graph_path = os.path.join(
        OUTPUT_DIR,
        "mse_vs_k.png"
    )

    plt.savefig(
        mse_graph_path,
        dpi=200
    )

    plt.close()

    # ========================================================
    # グラフ2：PSNR
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values,
        psnr_values
    )

    plt.axvline(
        best_k_psnr,
        linestyle="--",
        label=f"Best k = {best_k_psnr:.3f}"
    )

    plt.xlabel("Scale factor k")
    plt.ylabel("PSNR [dB]")
    plt.title("PSNR vs Scale Factor")
    plt.grid()
    plt.legend()
    plt.tight_layout()

    psnr_graph_path = os.path.join(
        OUTPUT_DIR,
        "psnr_vs_k.png"
    )

    plt.savefig(
        psnr_graph_path,
        dpi=200
    )

    plt.close()

    # ========================================================
    # グラフ3：SSIM
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values,
        ssim_values
    )

    plt.axvline(
        best_k_ssim,
        linestyle="--",
        label=f"Best k = {best_k_ssim:.3f}"
    )

    plt.xlabel("Scale factor k")
    plt.ylabel("SSIM")
    plt.title("SSIM vs Scale Factor")
    plt.grid()
    plt.legend()
    plt.tight_layout()

    ssim_graph_path = os.path.join(
        OUTPUT_DIR,
        "ssim_vs_k.png"
    )

    plt.savefig(
        ssim_graph_path,
        dpi=200
    )

    plt.close()

    # ========================================================
    # グラフ4：LPIPS
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values,
        lpips_values
    )

    plt.axvline(
        best_k_lpips,
        linestyle="--",
        label=f"Best k = {best_k_lpips:.3f}"
    )

    plt.xlabel("Scale factor k")
    plt.ylabel("LPIPS")
    plt.title("LPIPS vs Scale Factor")
    plt.grid()
    plt.legend()
    plt.tight_layout()

    lpips_graph_path = os.path.join(
        OUTPUT_DIR,
        "lpips_vs_k.png"
    )

    plt.savefig(
        lpips_graph_path,
        dpi=200
    )

    plt.close()

    # ========================================================
    # 比較用画像を作る
    # ========================================================

    # MSEで最適化された画像
    image_mse = apply_scale(
        image_b,
        best_k_mse
    )

    # SSIMで最適化された画像
    image_ssim = apply_scale(
        image_b,
        best_k_ssim
    )

    # LPIPSで最適化された画像
    image_lpips = apply_scale(
        image_b,
        best_k_lpips
    )

    plt.figure(figsize=(16, 4))

    # --------------------------------------------------------
    # Target A
    # --------------------------------------------------------
    plt.subplot(1, 5, 1)
    plt.imshow(image_a)
    plt.title("Target A")
    plt.axis("off")

    # --------------------------------------------------------
    # Original B
    # --------------------------------------------------------
    plt.subplot(1, 5, 2)
    plt.imshow(image_b)
    plt.title("Original B\nk = 1.0")
    plt.axis("off")

    # --------------------------------------------------------
    # MSE最適画像
    # --------------------------------------------------------
    plt.subplot(1, 5, 3)
    plt.imshow(image_mse)
    plt.title(
        f"MSE optimum\nk = {best_k_mse:.3f}"
    )
    plt.axis("off")

    # --------------------------------------------------------
    # SSIM最適画像
    # --------------------------------------------------------
    plt.subplot(1, 5, 4)
    plt.imshow(image_ssim)
    plt.title(
        f"SSIM optimum\nk = {best_k_ssim:.3f}"
    )
    plt.axis("off")

    # --------------------------------------------------------
    # LPIPS最適画像
    # --------------------------------------------------------
    plt.subplot(1, 5, 5)
    plt.imshow(image_lpips)
    plt.title(
        f"LPIPS optimum\nk = {best_k_lpips:.3f}"
    )
    plt.axis("off")

    plt.tight_layout()

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "comparison.png"
    )

    plt.savefig(
        comparison_path,
        dpi=200
    )

    plt.show()

    # ========================================================
    # 最適化された画像そのものを保存
    # ========================================================

    save_rgb_image(
        image_mse,
        os.path.join(
            OUTPUT_DIR,
            "optimized_MSE.png"
        )
    )

    save_rgb_image(
        image_ssim,
        os.path.join(
            OUTPUT_DIR,
            "optimized_SSIM.png"
        )
    )

    save_rgb_image(
        image_lpips,
        os.path.join(
            OUTPUT_DIR,
            "optimized_LPIPS.png"
        )
    )

    print("\n======================================")
    print("処理完了")
    print("======================================")

    print(
        f"結果は「{OUTPUT_DIR}」フォルダに保存されました。"
    )


# ============================================================
# 7. RGB画像保存関数
# ============================================================

def save_rgb_image(image, path):
    """
    0～1のRGB画像を8bit PNGとして保存する。

    OpenCVで保存するときはRGB→BGRへ戻す必要がある。
    """

    # 0～1 → 0～255
    image_8bit = np.clip(
        image * 255.0,
        0,
        255
    ).astype(np.uint8)

    # RGB → BGR
    image_bgr = cv2.cvtColor(
        image_8bit,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(
        path,
        image_bgr
    )


# ============================================================
# 8. プログラム開始
# ============================================================

if __name__ == "__main__":
    main()