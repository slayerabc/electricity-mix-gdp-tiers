from pathlib import Path
import argparse
import json
import logging
import pickle
import platform
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
import yaml

# =============================================================
# 1. THIẾT LẬP ĐƯỜNG DẪN VÀ IMPORT
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.co_cau_dien_gdp import (
    nap_du_lieu,
    lam_sach,
    thong_ke_lam_sach,
    TongHopDienGdp,
    tong_hop,
    tra_loi_cau_hoi,
)
from src.co_cau_dien_gdp.bieu_do import (
    ve_bieu_do_gdp,
    ve_bieu_do_mua,
    ve_bieu_do_nam,
)
from src.co_cau_dien_gdp.phan_tich import PhanTichXuHuongNam

logger = logging.getLogger(__name__)


# =============================================================
# 2. CÁC HÀM HỖ TRỢ
# =============================================================

def thiet_lap_logging(thu_muc_ket_qua: Path):
    """Ghi nhật ký chi tiết vào ket_qua/nhat_ky.log."""
    thu_muc_ket_qua.mkdir(parents=True, exist_ok=True)
    duong_dan_log = thu_muc_ket_qua / "nhat_ky.log"

    logging.basicConfig(
        filename=duong_dan_log,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        encoding="utf-8",
        force=True,
    )


def gia_tri_so(value):
    if pd.isna(value):
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, 2)


def gia_tri_nguyen(value):
    if pd.isna(value):
        return None
    return int(value)


def chuan_hoa_ten(ten):
    ten = unicodedata.normalize("NFD", str(ten))
    ten = "".join(c for c in ten if unicodedata.category(c) != "Mn")
    return ten.strip().lower()


def xac_dinh_mua(ten_mua):
    ten = chuan_hoa_ten(ten_mua)
    ten = ten.removeprefix("mua ").strip()
    bang_mua = {
        "xuan": "xuan", "spring": "xuan",
        "ha": "ha", "he": "ha", "summer": "ha",
        "thu": "thu", "autumn": "thu", "fall": "thu",
        "dong": "dong", "winter": "dong",
    }
    return bang_mua.get(ten)


def luu_bang(bang, ten_tep, thu_muc_bang: Path):
    if bang is None or bang.empty:
        logger.warning(f"Bảng {ten_tep} rỗng, không xuất CSV.")
        return None

    duong_dan = thu_muc_bang / ten_tep
    bang.to_csv(duong_dan, index=False, encoding="utf-8-sig")
    logger.info(f"Đã lưu bảng: {duong_dan}")
    return duong_dan


def chuyen_json(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return gia_tri_so(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def duong_dan_tuong_doi(path_obj: Path) -> str:
    try:
        return path_obj.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path_obj).as_posix()


def luu_cache(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def doc_cache(path: Path, buoc_truoc: str):
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy dữ liệu trung gian '{duong_dan_tuong_doi(path)}'. "
            f"Hãy chạy '--giai-doan {buoc_truoc}' trước."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


# =============================================================
# 3. CÁC HÀM XỬ LÝ TỪNG GIAI ĐOẠN
# =============================================================

def chay_nap(cau_hinh: dict, thu_muc_cache: Path):
    cfg_duong_dan = cau_hinh.get("duong_dan", {})
    cfg_tep = cau_hinh.get("tep_du_lieu", {})
    cfg_wb = cau_hinh.get("world_bank_api", {})

    thu_muc_raw = cfg_duong_dan.get("raw", "data/raw")
    tep_yearly = cfg_tep.get("san_luong_dien_theo_nam", "release_generation_yearly_lower.csv")
    tep_monthly = cfg_tep.get("san_luong_dien_theo_thang", "release_generation_monthly_lower.csv")
    duong_dan_wb_str = cfg_wb.get("duong_dan_bo_dem", "data/external/world_bank_gdp_ppp.json")

    path_yearly = PROJECT_ROOT / thu_muc_raw / tep_yearly
    path_monthly = PROJECT_ROOT / thu_muc_raw / tep_monthly
    path_wb = PROJECT_ROOT / duong_dan_wb_str

    logger.info(f"Đang nạp dữ liệu từ: {path_yearly}, {path_monthly}, {path_wb}")
    du_lieu_tho = {
        "yearly": nap_du_lieu(path_yearly),
        "monthly": nap_du_lieu(path_monthly),
        "wb": nap_du_lieu(path_wb),
        "paths": {
            "yearly": duong_dan_tuong_doi(path_yearly),
            "monthly": duong_dan_tuong_doi(path_monthly),
            "wb": duong_dan_tuong_doi(path_wb),
        },
    }
    luu_cache(du_lieu_tho, thu_muc_cache / "buoc_nap.pkl")
    logger.info("Đọc dữ liệu hoàn tất.")
    return du_lieu_tho


def chay_lam_sach(thu_muc_cache: Path, du_lieu_tho=None):
    if du_lieu_tho is None:
        du_lieu_tho = doc_cache(thu_muc_cache / "buoc_nap.pkl", "nap")

    df_ember_yearly = du_lieu_tho["yearly"]
    df_ember_monthly = du_lieu_tho["monthly"]
    df_wb = du_lieu_tho["wb"]

    df_cleaned_yearly = lam_sach(df=df_ember_yearly)
    df_cleaned_monthly = lam_sach(df=df_ember_monthly)
    df_cleaned_wb = lam_sach(df=df_wb)

    tk_yearly = thong_ke_lam_sach(df_ember_yearly, df_cleaned_yearly)
    tk_monthly = thong_ke_lam_sach(df_ember_monthly, df_cleaned_monthly)
    tk_wb = thong_ke_lam_sach(df_wb, df_cleaned_wb)

    du_lieu_sach = {
        "yearly": df_cleaned_yearly,
        "monthly": df_cleaned_monthly,
        "wb": df_cleaned_wb,
        "paths": du_lieu_tho["paths"],
        "so_dong_tho": int(len(df_ember_yearly) + len(df_ember_monthly) + len(df_wb)),
        "so_dong_sach": int(len(df_cleaned_yearly) + len(df_cleaned_monthly) + len(df_cleaned_wb)),
        "thong_ke_tong_hop": {
            "gia_tri_thieu": int(tk_yearly["gia_tri_thieu"] + tk_monthly["gia_tri_thieu"] + tk_wb["gia_tri_thieu"]),
            "ban_ghi_trung": int(tk_yearly["ban_ghi_trung"] + tk_monthly["ban_ghi_trung"] + tk_wb["ban_ghi_trung"]),
            "kieu_sai": int(tk_yearly["kieu_sai"] + tk_monthly["kieu_sai"] + tk_wb["kieu_sai"]),
            "danh_muc_chuan_hoa": int(
                tk_yearly["danh_muc_chuan_hoa"] + tk_monthly["danh_muc_chuan_hoa"] + tk_wb["danh_muc_chuan_hoa"]
            ),
        },
    }
    luu_cache(du_lieu_sach, thu_muc_cache / "buoc_lam_sach.pkl")
    logger.info("Làm sạch dữ liệu hoàn tất.")
    return du_lieu_sach


def chay_phan_tich(cau_hinh: dict, thu_muc_bang: Path, thu_muc_cache: Path, du_lieu_sach=None):
    if du_lieu_sach is None:
        du_lieu_sach = doc_cache(thu_muc_cache / "buoc_lam_sach.pkl", "lam-sach")

    df_cleaned_monthly = du_lieu_sach["monthly"]
    df_cleaned_yearly = du_lieu_sach["yearly"]
    df_cleaned_wb = du_lieu_sach["wb"]

    df_merged = tong_hop(
        df_monthly=df_cleaned_monthly,
        df_yearly=df_cleaned_yearly,
        df_world_bank=df_cleaned_wb,
        config=cau_hinh,
    )
    logger.info(f"Tổng hợp dữ liệu hoàn tất. Số dòng: {len(df_merged):,}")

    danh_sach_bang_da_luu: list[str] = []
    p_tong_hop = luu_bang(df_merged, "du_lieu_tong_hop.csv", thu_muc_bang)
    if p_tong_hop is not None:
        danh_sach_bang_da_luu.append(duong_dan_tuong_doi(p_tong_hop))

    bo_tong_hop = TongHopDienGdp(
        df_monthly=df_cleaned_monthly,
        df_yearly=df_cleaned_yearly,
        df_world_bank=df_cleaned_wb,
        config=cau_hinh,
    )
    ket_qua_pt = tra_loi_cau_hoi(bo_tong_hop, theo=["gdp", "nam", "mua"])
    pt_nam_tieu_bieu = PhanTichXuHuongNam(
        df_nam=bo_tong_hop.tinh_ty_trong(df=df_cleaned_yearly),
        cau_hinh=cau_hinh,
    )
    bang_tieu_bieu_nam = pt_nam_tieu_bieu.chon_quoc_gia_tieu_bieu(
        ket_qua_pt["nam"]["bang_quoc_gia_tieu_bieu"]
    )

    cac_bang = {
        "trung_vi_tai_tao_theo_nhom_gdp.csv": ket_qua_pt["gdp"]["bang_trung_vi_gdp"],
        "chenh_lech_q4_q1_theo_nam.csv": ket_qua_pt["gdp"]["bang_chenh_lech_gdp"],
        "co_cau_nguon_theo_nhom_gdp.csv": ket_qua_pt["gdp"]["bang_co_cau_gdp"],
        "co_cau_nguon_theo_nam.csv": ket_qua_pt["nam"]["bang_theo_nam"],
        "bien_dong_nguon_theo_nam.csv": ket_qua_pt["nam"]["bang_bien_dong_nam"],
        "so_sanh_quoc_gia.csv": ket_qua_pt["nam"]["bang_quoc_gia_tieu_bieu"],
        "co_cau_nguon_theo_mua.csv": ket_qua_pt["mua"]["bang_theo_mua"],
        "co_cau_nguon_theo_nam_mua.csv": ket_qua_pt["mua"]["bang_theo_nam_mua"],
    }

    for ten_tep, bang in cac_bang.items():
        p_bang = luu_bang(bang, ten_tep, thu_muc_bang)
        if p_bang is not None:
            danh_sach_bang_da_luu.append(duong_dan_tuong_doi(p_bang))

    du_lieu_pt = {
        "ket_qua_pt": ket_qua_pt,
        "bang_tieu_bieu_nam": bang_tieu_bieu_nam,
        "danh_sach_bang_da_luu": danh_sach_bang_da_luu,
        "du_lieu_sach_meta": {
            "so_dong_tho": du_lieu_sach["so_dong_tho"],
            "so_dong_sach": du_lieu_sach["so_dong_sach"],
            "thong_ke_tong_hop": du_lieu_sach["thong_ke_tong_hop"],
            "paths": du_lieu_sach["paths"],
        },
    }
    luu_cache(du_lieu_pt, thu_muc_cache / "buoc_phan_tich.pkl")
    logger.info("Phân tích GDP, năm và mùa hoàn tất.")
    return du_lieu_pt


def chay_bieu_do(
    cau_hinh: dict,
    thu_muc_anh: Path,
    thu_muc_cache: Path,
    thoi_diem_bat_dau: float,
    du_lieu_pt=None,
):
    if du_lieu_pt is None:
        du_lieu_pt = doc_cache(thu_muc_cache / "buoc_phan_tich.pkl", "phan-tich")

    ket_qua_pt = du_lieu_pt["ket_qua_pt"]
    danh_sach_bang_da_luu = du_lieu_pt["danh_sach_bang_da_luu"]
    meta = du_lieu_pt["du_lieu_sach_meta"]

    gdp = ket_qua_pt["gdp"]
    bang_co_cau_gdp = gdp["bang_co_cau_gdp"]
    tom_tat_gdp = gdp["tom_tat_gdp"]
    cac_nam_gdp = gdp["cac_nam_gdp"]

    nam = ket_qua_pt["nam"]
    nam_dau = nam["nam_dau"]
    nam_cuoi = nam["nam_cuoi"]
    cac_nam_nam = nam["cac_nam_nam"]

    mua_kq = ket_qua_pt["mua"]
    bang_theo_mua = mua_kq["bang_theo_mua"]
    tom_tat_mua = mua_kq["tom_tat_mua"]
    cac_nam_mua = mua_kq["cac_nam_mua"]

    logger.info("Bắt đầu vẽ biểu đồ...")
    anh_da_luu: list[Path] = []
    anh_da_luu.extend(
        ve_bieu_do_gdp(
            bang_trung_vi=gdp["bang_trung_vi_gdp"],
            bang_chenh_lech=gdp["bang_chenh_lech_gdp"],
            bang_co_cau=bang_co_cau_gdp,
            thu_muc_ra=thu_muc_anh,
            cau_hinh=cau_hinh,
        )
    )
    bang_tieu_bieu = du_lieu_pt.get("bang_tieu_bieu_nam")
    if bang_tieu_bieu is None or bang_tieu_bieu.empty:
        bang_tieu_bieu = nam["bang_quoc_gia_tieu_bieu"]
    anh_da_luu.extend(
        ve_bieu_do_nam(
            bang_nam=nam["bang_theo_nam"],
            bang_tieu_bieu=bang_tieu_bieu,
            thu_muc_ra=thu_muc_anh,
            cau_hinh=cau_hinh,
        )
    )
    anh_da_luu.extend(
        ve_bieu_do_mua(
            bang_theo_mua=bang_theo_mua,
            bang_theo_nam_mua=mua_kq["bang_theo_nam_mua"],
            thu_muc_ra=thu_muc_anh,
            config=cau_hinh,
        )
    )
    danh_sach_hinh_da_luu = [duong_dan_tuong_doi(p) for p in anh_da_luu]
    logger.info("Đã lưu biểu đồ hoàn tất.")

    cau_hoi_nghien_cuu = cau_hinh.get("cau_hoi") or (
        "Giai đoạn 2000–2025, tỷ trọng điện tái tạo trung vị chênh lệch "
        "bao nhiêu điểm phần trăm giữa các nhóm quốc gia phân tầng theo GDP "
        "bình quân đầu người (PPP, giá cố định 2021), đồng thời cơ cấu các "
        "nguồn phát điện chính (thủy điện, gió, mặt trời, hóa thạch) biến "
        "động ra sao theo năm và theo mùa?"
    )

    anh_xa_cot = {
        "tai_tao": "Renewable Share",
        "thuy_dien": "Hydro Share",
        "gio": "Wind Share",
        "mat_troi": "Solar Share",
        "hoa_thach": "Fossil Share",
    }

    ty_trong_theo_mua = {}
    for _, dong in bang_theo_mua.iterrows():
        mua = xac_dinh_mua(dong["Season"])
        if mua is None:
            logger.warning(f"Không nhận diện được mùa {dong['Season']}")
            continue
        ty_trong_theo_mua[mua] = {
            ten: gia_tri_so(dong[cot])
            for ten, cot in anh_xa_cot.items()
            if cot in dong.index
        }

    mua_cao_nhat_raw = tom_tat_mua.get("mua_tai_tao_cao_nhat")
    mua_thap_nhat_raw = tom_tat_mua.get("mua_tai_tao_thap_nhat")
    mua_cao_nhat = xac_dinh_mua(mua_cao_nhat_raw) or mua_cao_nhat_raw
    mua_thap_nhat = xac_dinh_mua(mua_thap_nhat_raw) or mua_thap_nhat_raw

    nhan_nhom_gdp = (
        cau_hinh.get("phan_tich", {})
        .get("nhom_gdp", {})
        .get("nhan", list(bang_co_cau_gdp["gdp_tier"]))
    )

    ket_qua_chi_tiet = {
        "cau_hoi_nghien_cuu": cau_hoi_nghien_cuu,
        "pham_vi_du_lieu": {
            "phan_tich_gdp": {
                "nam_bat_dau": int(min(cac_nam_gdp)),
                "nam_ket_thuc": int(max(cac_nam_gdp)),
                "so_nam_hop_le": int(len(cac_nam_gdp)),
            },
            "phan_tich_nam": {
                "nam_bat_dau": int(min(cac_nam_nam)),
                "nam_ket_thuc": int(max(cac_nam_nam)),
            },
            "phan_tich_mua": {
                "nam_bat_dau": int(min(cac_nam_mua)),
                "nam_ket_thuc": int(max(cac_nam_mua)),
            },
        },
        "chenh_lech_theo_gdp": {
            "don_vi": "diem_phan_tram",
            "trung_vi_chenh_lech_q4_q1": gia_tri_so(tom_tat_gdp.get("trung_vi_chenh_lech_diem_pt")),
            "chenh_lech_dau_ky": gia_tri_so(tom_tat_gdp.get("chenh_lech_nam_dau_diem_pt")),
            "chenh_lech_cuoi_ky": gia_tri_so(tom_tat_gdp.get("chenh_lech_nam_cuoi_diem_pt")),
            "nam_chenh_lech_lon_nhat": gia_tri_nguyen(tom_tat_gdp.get("nam_chenh_lech_cao_nhat")),
            "chenh_lech_lon_nhat": gia_tri_so(tom_tat_gdp.get("chenh_lech_cao_nhat_diem_pt")),
            "nam_chenh_lech_nho_nhat": gia_tri_nguyen(tom_tat_gdp.get("nam_chenh_lech_thap_nhat")),
            "chenh_lech_nho_nhat": gia_tri_so(tom_tat_gdp.get("chenh_lech_thap_nhat_diem_pt")),
            "trung_vi_ty_trong_tai_tao_theo_nhom_pct": {
                f"Q{i + 1}": (
                    gia_tri_so(
                        bang_co_cau_gdp.loc[
                            bang_co_cau_gdp["gdp_tier"] == nhom,
                            "renewable_trung_vi_pct",
                        ].iloc[0]
                    )
                    if not bang_co_cau_gdp.loc[bang_co_cau_gdp["gdp_tier"] == nhom].empty
                    else None
                )
                for i, nhom in enumerate(nhan_nhom_gdp)
            },
        },
        "bien_dong_theo_nam": {
            "don_vi": "phan_tram_va_diem_phan_tram",
            "thuy_dien": {
                "ty_trong_dau_ky_pct": gia_tri_so(nam_dau["ty_trong_thuy_dien_khu_vuc_pct"]),
                "ty_trong_cuoi_ky_pct": gia_tri_so(nam_cuoi["ty_trong_thuy_dien_khu_vuc_pct"]),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_thuy_dien_khu_vuc_pct"] - nam_dau["ty_trong_thuy_dien_khu_vuc_pct"]
                ),
            },
            "gio": {
                "ty_trong_dau_ky_pct": gia_tri_so(nam_dau["ty_trong_gio_khu_vuc_pct"]),
                "ty_trong_cuoi_ky_pct": gia_tri_so(nam_cuoi["ty_trong_gio_khu_vuc_pct"]),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_gio_khu_vuc_pct"] - nam_dau["ty_trong_gio_khu_vuc_pct"]
                ),
            },
            "mat_troi": {
                "ty_trong_dau_ky_pct": gia_tri_so(nam_dau["ty_trong_mat_troi_khu_vuc_pct"]),
                "ty_trong_cuoi_ky_pct": gia_tri_so(nam_cuoi["ty_trong_mat_troi_khu_vuc_pct"]),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_mat_troi_khu_vuc_pct"] - nam_dau["ty_trong_mat_troi_khu_vuc_pct"]
                ),
            },
            "hoa_thach": {
                "ty_trong_dau_ky_pct": gia_tri_so(nam_dau["ty_trong_hoa_thach_khu_vuc_pct"]),
                "ty_trong_cuoi_ky_pct": gia_tri_so(nam_cuoi["ty_trong_hoa_thach_khu_vuc_pct"]),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_hoa_thach_khu_vuc_pct"] - nam_dau["ty_trong_hoa_thach_khu_vuc_pct"]
                ),
            },
        },
        "bien_dong_theo_mua": {
            "don_vi": "phan_tram",
            "ty_trong_theo_mua": ty_trong_theo_mua,
            "mua_tai_tao_cao_nhat": mua_cao_nhat,
            "mua_tai_tao_thap_nhat": mua_thap_nhat,
            "chenh_lech_tai_tao_cao_nhat_thap_nhat_diem_pt": gia_tri_so(
                tom_tat_mua.get("chenh_lech_tai_tao_giua_mua_diem_pt")
            ),
        },
    }

    du_lieu_json_cuoi = {
        "nhom": str(cau_hinh.get("nhom", 24)),
        "thanh_vien": [
            str(tv) for tv in cau_hinh.get("thanh_vien", ["24280053", "24280070", "24280074", "24280092"])
        ],
        "cau_hoi": cau_hoi_nghien_cuu,
        "nguon_du_lieu": cau_hinh.get(
            "nguon_du_lieu",
            [
                {"ten": "Ember Yearly Electricity Generation", "loai": "csv", "duong_dan": meta["paths"]["yearly"]},
                {"ten": "Ember Monthly Electricity Generation", "loai": "csv", "duong_dan": meta["paths"]["monthly"]},
                {"ten": "World Bank GDP per capita, PPP (constant 2021 international $)", "loai": "json", "duong_dan": meta["paths"]["wb"]},
            ],
        ),
        "so_dong_tho": meta["so_dong_tho"],
        "so_dong_sach": meta["so_dong_sach"],
        "thong_ke_lam_sach": meta["thong_ke_tong_hop"],
        "ket_qua": ket_qua_chi_tiet,
        "hinh": danh_sach_hinh_da_luu,
        "bang": danh_sach_bang_da_luu,
        "seed": int(cau_hinh.get("seed", 2026)),
        "phien_ban_python": str(cau_hinh.get("phien_ban_python", platform.python_version())),
        "thoi_gian_chay_giay": round(time.perf_counter() - thoi_diem_bat_dau, 2),
    }

    duong_dan_json = PROJECT_ROOT / cau_hinh.get("duong_dan", {}).get("tom_tat", "ket_qua/tom_tat.json")
    duong_dan_json.parent.mkdir(parents=True, exist_ok=True)
    with open(duong_dan_json, "w", encoding="utf-8") as f:
        json.dump(du_lieu_json_cuoi, f, ensure_ascii=False, indent=4, allow_nan=False, default=chuyen_json)

    logger.info(f"Đã xuất file JSON: {duong_dan_json}")
    return du_lieu_json_cuoi


# =============================================================
# 4. HÀM MAIN (ĐIỂM VÀO CHƯƠNG TRÌNH)
# =============================================================

def main():
    parser = argparse.ArgumentParser(description="Điểm vào chính của chương trình phân tích cơ cấu điện & GDP.")
    parser.add_argument(
        "--giai-doan",
        required=True,
        choices=["nap", "lam-sach", "phan-tich", "bieu-do", "tat-ca"],
        help="Giai đoạn cần thực thi",
    )
    parser.add_argument(
        "--cau-hinh",
        default="cau_hinh.yaml",
        help="Đường dẫn tới tệp cấu hình YAML (mặc định: cau_hinh.yaml)",
    )
    args = parser.parse_args()

    thoi_diem_bat_dau = time.perf_counter()
    buoc_hien_tai = "khoi-tao"

    try:
        duong_dan_cau_hinh = Path(args.cau_hinh)
        if not duong_dan_cau_hinh.is_absolute():
            duong_dan_cau_hinh = PROJECT_ROOT / duong_dan_cau_hinh

        if not duong_dan_cau_hinh.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {args.cau_hinh}")

        with open(duong_dan_cau_hinh, encoding="utf-8") as f:
            cau_hinh = yaml.safe_load(f) or {}

        cfg_duong_dan = cau_hinh.get("duong_dan", {})
        thu_muc_ket_qua = PROJECT_ROOT / cfg_duong_dan.get("ket_qua", "ket_qua")
        thu_muc_bang = PROJECT_ROOT / cfg_duong_dan.get("bang", "ket_qua/bang")
        thu_muc_anh = PROJECT_ROOT / cfg_duong_dan.get("hinh", "ket_qua/anh")
        thu_muc_cache = thu_muc_ket_qua / ".cache"

        thiet_lap_logging(thu_muc_ket_qua)
        thu_muc_bang.mkdir(parents=True, exist_ok=True)
        thu_muc_anh.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 60)
        logger.info(f"BẮT ĐẦU CHẠY: --giai-doan {args.giai_doan} --cau-hinh {args.cau_hinh}")

        danh_sach_buoc = (
            ["nap", "lam-sach", "phan-tich", "bieu-do"]
            if args.giai_doan == "tat-ca"
            else [args.giai_doan]
        )

        du_lieu_tho = None
        du_lieu_sach = None
        du_lieu_pt = None

        for buoc in danh_sach_buoc:
            buoc_hien_tai = buoc
            if buoc == "nap":
                du_lieu_tho = chay_nap(cau_hinh, thu_muc_cache)
            elif buoc == "lam-sach":
                du_lieu_sach = chay_lam_sach(thu_muc_cache, du_lieu_tho=du_lieu_tho)
            elif buoc == "phan-tich":
                du_lieu_pt = chay_phan_tich(
                    cau_hinh, thu_muc_bang, thu_muc_cache, du_lieu_sach=du_lieu_sach
                )
            elif buoc == "bieu-do":
                chay_bieu_do(
                    cau_hinh,
                    thu_muc_anh,
                    thu_muc_cache,
                    thoi_diem_bat_dau,
                    du_lieu_pt=du_lieu_pt,
                )

            # In ra màn hình đúng 1 dòng theo yêu cầu đề bài
            print(f"[xong] {buoc}")

        logger.info(f"HOÀN TẤT TRONG {round(time.perf_counter() - thoi_diem_bat_dau, 2)}s")

    except KeyError as e:
        thong_bao = f"Lỗi ở giai đoạn '{buoc_hien_tai}': Thiếu cột hoặc khóa cấu hình {e}"
        logger.error(thong_bao)
        print(thong_bao, file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        thong_bao = f"Lỗi ở giai đoạn '{buoc_hien_tai}': {str(e)}"
        logger.error(thong_bao)
        print(thong_bao, file=sys.stderr)
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()