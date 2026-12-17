from pathlib import Path
import sys
import json
import time
import platform
import unicodedata

import yaml
import pandas as pd
import numpy as np

# =============================================================
# 1. THIẾT LẬP ĐƯỜNG DẪN VÀ IMPORT
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
OUT_DIR = PROJECT_ROOT
DATA_DIR = PROJECT_ROOT / "data"

THU_MUC_KET_QUA = OUT_DIR / "ket_qua"
THU_MUC_BANG = THU_MUC_KET_QUA / "bang"
THU_MUC_ANH = THU_MUC_KET_QUA / "anh"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.co_cau_dien_gdp.nap import nap_du_lieu
from src.co_cau_dien_gdp.lam_sach import lam_sach, thong_ke_lam_sach

from src.co_cau_dien_gdp.phan_tich import (
    TongHopDienGdp,
    PhanTichNhomGdp,
    PhanTichXuHuongNam,
    PhanTichTheoMua,
)

from src.co_cau_dien_gdp.bieu_do import (
    ve_bieu_do_gdp,
    ve_bieu_do_nam,
    ve_bieu_do_mua,
)


# =============================================================
# 2. CÁC HÀM HỖ TRỢ
# =============================================================

def gia_tri_so(value):
    """Chuyển giá trị thành số Python; NaN/Inf trả về None."""
    if pd.isna(value):
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, 2)


def gia_tri_nguyen(value):
    """Chuyển giá trị thành số nguyên Python."""
    if pd.isna(value):
        return None
    return int(value)


def chuan_hoa_ten(ten):
    """Bỏ dấu và chuyển tên mùa về chữ thường."""
    ten = unicodedata.normalize("NFD", str(ten))
    ten = "".join(
        c for c in ten
        if unicodedata.category(c) != "Mn"
    )
    return ten.strip().lower()


def xac_dinh_mua(ten_mua):
    """Ánh xạ tên mùa sang khóa JSON."""
    ten = chuan_hoa_ten(ten_mua)
    ten = ten.removeprefix("mua ").strip()

    bang_mua = {
        "xuan": "xuan",
        "spring": "xuan",
        "ha": "ha",
        "he": "ha",
        "summer": "ha",
        "thu": "thu",
        "autumn": "thu",
        "fall": "thu",
        "dong": "dong",
        "winter": "dong",
    }
    return bang_mua.get(ten)


def luu_bang(bang, ten_tep, thu_muc_bang=THU_MUC_BANG):
    """Lưu DataFrame thành CSV trong thư mục bang."""
    if bang is None or bang.empty:
        print(f"Cảnh báo: Bảng {ten_tep} rỗng, không xuất CSV.")
        return None

    duong_dan = thu_muc_bang / ten_tep
    bang.to_csv(
        duong_dan,
        index=False,
        encoding="utf-8-sig"
    )
    print(f"Đã lưu bảng: {duong_dan}")
    return duong_dan


def chuyen_json(value):
    """Chuyển các kiểu dữ liệu NumPy/Pandas về kiểu JSON hợp lệ."""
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
    """Chuyển đường dẫn tuyệt đối về chuỗi tương đối theo PROJECT_ROOT (chuẩn POSIX)."""
    try:
        return path_obj.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path_obj).as_posix()


# =============================================================
# 3. HÀM MAIN
# =============================================================

def main():
    thoi_diem_bat_dau = time.perf_counter()

    # =========================================================
    # 1. ĐỌC CẤU HÌNH VÀ XÁC ĐỊNH THƯ MỤC ĐẦU RA
    # =========================================================

    with open(
        PROJECT_ROOT / "cau_hinh.yaml",
        encoding="utf-8"
    ) as f:
        cau_hinh = yaml.safe_load(f)

    cfg_duong_dan = cau_hinh.get("duong_dan", {})
    cfg_tep = cau_hinh.get("tep_du_lieu", {})
    cfg_wb = cau_hinh.get("world_bank_api", {})

    thu_muc_ket_qua = PROJECT_ROOT / cfg_duong_dan.get("ket_qua", "ket_qua")
    thu_muc_bang = PROJECT_ROOT / cfg_duong_dan.get("bang", "ket_qua/bang")
    thu_muc_anh = PROJECT_ROOT / cfg_duong_dan.get("hinh", "ket_qua/anh")

    thu_muc_ket_qua.mkdir(parents=True, exist_ok=True)
    thu_muc_bang.mkdir(parents=True, exist_ok=True)
    thu_muc_anh.mkdir(parents=True, exist_ok=True)

    # Lấy đường dẫn nguồn dữ liệu từ cau_hinh.yaml (nếu thiếu thì dùng mặc định)
    thu_muc_raw = cfg_duong_dan.get("raw", "data/raw")
    tep_yearly = cfg_tep.get("san_luong_dien_theo_nam", "release_generation_yearly_lower.csv")
    tep_monthly = cfg_tep.get("san_luong_dien_theo_thang", "release_generation_monthly_lower.csv")
    duong_dan_wb_str = cfg_wb.get("duong_dan_bo_dem", "data/external/world_bank_gdp_ppp.json")

    path_yearly = PROJECT_ROOT / thu_muc_raw / tep_yearly
    path_monthly = PROJECT_ROOT / thu_muc_raw / tep_monthly
    path_wb = PROJECT_ROOT / duong_dan_wb_str

    print("=" * 60)
    print("BẮT ĐẦU QUY TRÌNH PHÂN TÍCH")
    print("=" * 60)

    df_ember_yearly = nap_du_lieu(path_yearly)
    df_ember_monthly = nap_du_lieu(path_monthly)
    df_wb = nap_du_lieu(path_wb)

    print("\nĐọc dữ liệu hoàn tất.")

    # =========================================================
    # 2. LÀM SẠCH DỮ LIỆU VÀ THỐNG KÊ LÀM SẠCH
    # =========================================================

    df_cleaned_yearly = lam_sach(df=df_ember_yearly)
    df_cleaned_monthly = lam_sach(df=df_ember_monthly)
    df_cleaned_wb = lam_sach(df=df_wb)

    tk_yearly = thong_ke_lam_sach(df_ember_yearly, df_cleaned_yearly)
    tk_monthly = thong_ke_lam_sach(df_ember_monthly, df_cleaned_monthly)
    tk_wb = thong_ke_lam_sach(df_wb, df_cleaned_wb)

    so_dong_tho = int(len(df_ember_yearly) + len(df_ember_monthly) + len(df_wb))
    so_dong_sach = int(len(df_cleaned_yearly) + len(df_cleaned_monthly) + len(df_cleaned_wb))

    thong_ke_tong_hop = {
        "gia_tri_thieu": int(
            tk_yearly["gia_tri_thieu"]
            + tk_monthly["gia_tri_thieu"]
            + tk_wb["gia_tri_thieu"]
        ),
        "ban_ghi_trung": int(
            tk_yearly["ban_ghi_trung"]
            + tk_monthly["ban_ghi_trung"]
            + tk_wb["ban_ghi_trung"]
        ),
        "kieu_sai": int(
            tk_yearly["kieu_sai"]
            + tk_monthly["kieu_sai"]
            + tk_wb["kieu_sai"]
        ),
        "danh_muc_chuan_hoa": int(
            tk_yearly["danh_muc_chuan_hoa"]
            + tk_monthly["danh_muc_chuan_hoa"]
            + tk_wb["danh_muc_chuan_hoa"]
        ),
    }

    print("\nLàm sạch dữ liệu hoàn tất.")

    # =========================================================
    # 3. TỔNG HỢP VÀ GHÉP GDP
    # =========================================================

    tong_hop = TongHopDienGdp(
        df_monthly=df_cleaned_monthly,
        df_yearly=df_cleaned_yearly,
        df_world_bank=df_cleaned_wb,
        config=cau_hinh
    )

    df_merged = tong_hop.tong_hop_quy_trinh()

    print("\nTổng hợp dữ liệu hoàn tất.")
    print(f"Số dòng dữ liệu: {len(df_merged):,}")

    danh_sach_bang_da_luu: list[str] = []

    p_tong_hop = luu_bang(df_merged, "du_lieu_tong_hop.csv", thu_muc_bang)
    if p_tong_hop is not None:
        danh_sach_bang_da_luu.append(duong_dan_tuong_doi(p_tong_hop))

    # =========================================================
    # 4. PHÂN TÍCH THEO NHÓM GDP
    # =========================================================

    pt_gdp = PhanTichNhomGdp(
        df_gdp=df_merged,
        cau_hinh=cau_hinh
    )

    bang_trung_vi_gdp = pt_gdp.trung_vi_tai_tao_theo_nam()
    bang_chenh_lech_gdp = pt_gdp.chenh_lech_q4_q1_theo_nam()
    bang_co_cau_gdp = pt_gdp.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False)
    tom_tat_gdp = pt_gdp.phan_tich_bien_dong_chenh_lech()

    du_lieu_gdp = pt_gdp.du_lieu
    cac_nam_gdp = sorted(du_lieu_gdp["Year"].dropna().unique())

    print("\nPhân tích GDP hoàn tất.")

    # =========================================================
    # 5. PHÂN TÍCH CƠ CẤU NGUỒN ĐIỆN THEO NĂM
    # =========================================================

    pt_nam = PhanTichXuHuongNam(
        df_nam=df_merged,
        cau_hinh=cau_hinh
    )

    bang_theo_nam = pt_nam.thong_ke_co_cau_theo_nam()
    bang_theo_nam = bang_theo_nam.sort_values("Year").reset_index(drop=True)

    bang_bien_dong_nam = pt_nam.tim_bien_dong_chu_y(bang_nam=bang_theo_nam)
    bang_quoc_gia_tieu_bieu = pt_nam.so_sanh_quoc_gia()

    nam_dau = bang_theo_nam.iloc[0]
    nam_cuoi = bang_theo_nam.iloc[-1]
    cac_nam_nam = sorted(bang_theo_nam["Year"].dropna().unique())

    print("\nPhân tích theo năm hoàn tất.")

    # =========================================================
    # 6. PHÂN TÍCH CƠ CẤU NGUỒN ĐIỆN THEO MÙA
    # =========================================================

    pt_mua = PhanTichTheoMua(
        bo_tong_hop=tong_hop,
        config=cau_hinh
    )

    ket_qua_mua = pt_mua.chay_phan_tich(
        df=df_cleaned_monthly,
        ghi_tep=False
    )

    bang_theo_mua = ket_qua_mua["bang_theo_mua"]
    bang_theo_nam_mua = ket_qua_mua["bang_theo_nam_mua"]
    tom_tat_mua = ket_qua_mua["khac_biet"]
    cac_nam_mua = sorted(bang_theo_nam_mua["Year"].dropna().unique())

    print("\nPhân tích theo mùa hoàn tất.")

    # =========================================================
    # 7. LƯU CÁC BẢNG CSV
    # =========================================================

    cac_bang = {
        "trung_vi_tai_tao_theo_nhom_gdp.csv": bang_trung_vi_gdp,
        "chenh_lech_q4_q1_theo_nam.csv": bang_chenh_lech_gdp,
        "co_cau_nguon_theo_nhom_gdp.csv": bang_co_cau_gdp,
        "co_cau_nguon_theo_nam.csv": bang_theo_nam,
        "bien_dong_nguon_theo_nam.csv": bang_bien_dong_nam,
        "so_sanh_quoc_gia.csv": bang_quoc_gia_tieu_bieu,
        "co_cau_nguon_theo_mua.csv": bang_theo_mua,
        "co_cau_nguon_theo_nam_mua.csv": bang_theo_nam_mua,
    }

    for ten_tep, bang in cac_bang.items():
        p_bang = luu_bang(bang, ten_tep, thu_muc_bang)
        if p_bang is not None:
            danh_sach_bang_da_luu.append(duong_dan_tuong_doi(p_bang))

    # =========================================================
    # 8. VẼ VÀ LƯU BIỂU ĐỒ
    # =========================================================

    print("\nBắt đầu vẽ biểu đồ...")

    anh_gdp = ve_bieu_do_gdp(
        bang_trung_vi=bang_trung_vi_gdp,
        bang_chenh_lech=bang_chenh_lech_gdp,
        bang_co_cau=bang_co_cau_gdp,
        thu_muc_ra=thu_muc_anh,
        cau_hinh=cau_hinh
    )

    anh_nam = ve_bieu_do_nam(
        bang_nam=bang_theo_nam,
        bang_tieu_bieu=bang_quoc_gia_tieu_bieu,
        thu_muc_ra=thu_muc_anh,
        cau_hinh=cau_hinh
    )

    anh_mua = ve_bieu_do_mua(
        bang_theo_mua=bang_theo_mua,
        bang_theo_nam_mua=bang_theo_nam_mua,
        thu_muc_ra=thu_muc_anh,
        config=cau_hinh
    )

    danh_sach_hinh_da_luu = [
        duong_dan_tuong_doi(p) for p in (anh_gdp + anh_nam + anh_mua)
    ]

    print("\nĐã lưu biểu đồ hoàn tất.")

    # =========================================================
    # 9. TẠO KẾT QUẢ JSON THEO SCHEMA
    # =========================================================

    cau_hoi_nghien_cuu = (
        cau_hinh.get("cau_hoi")
        or (
            "Giai đoạn 2000–2025, tỷ trọng điện tái tạo trung vị chênh lệch "
            "bao nhiêu điểm phần trăm giữa các nhóm quốc gia phân tầng theo GDP "
            "bình quân đầu người (PPP, giá cố định 2021), đồng thời cơ cấu các "
            "nguồn phát điện chính (thủy điện, gió, mặt trời, hóa thạch) biến "
            "động ra sao theo năm và theo mùa?"
        )
    )

    anh_xa_cot = {
        "tai_tao": "Renewable Share",
        "thuy_dien": "Hydro Share",
        "gio": "Wind Share",
        "mat_troi": "Solar Share",
        "hoa_thach": "Fossil Share"
    }

    ty_trong_theo_mua = {}
    for _, dong in bang_theo_mua.iterrows():
        mua = xac_dinh_mua(dong["Season"])
        if mua is None:
            print(f"Cảnh báo: Không nhận diện được mùa {dong['Season']}")
            continue

        ty_trong_theo_mua[mua] = {
            ten: gia_tri_so(dong[cot])
            for ten, cot in anh_xa_cot.items()
            if cot in dong.index
        }

    # Chuẩn hóa tên mùa cao nhất / thấp nhất về khóa (xuan/ha/thu/dong) nếu ánh xạ được
    mua_cao_nhat_raw = tom_tat_mua.get("mua_tai_tao_cao_nhat")
    mua_thap_nhat_raw = tom_tat_mua.get("mua_tai_tao_thap_nhat")
    mua_cao_nhat = xac_dinh_mua(mua_cao_nhat_raw) or mua_cao_nhat_raw
    mua_thap_nhat = xac_dinh_mua(mua_thap_nhat_raw) or mua_thap_nhat_raw

    ket_qua_chi_tiet = {
        "cau_hoi_nghien_cuu": cau_hoi_nghien_cuu,
        "pham_vi_du_lieu": {
            "phan_tich_gdp": {
                "nam_bat_dau": int(min(cac_nam_gdp)),
                "nam_ket_thuc": int(max(cac_nam_gdp)),
                "so_nam_hop_le": int(len(cac_nam_gdp))
            },
            "phan_tich_nam": {
                "nam_bat_dau": int(min(cac_nam_nam)),
                "nam_ket_thuc": int(max(cac_nam_nam))
            },
            "phan_tich_mua": {
                "nam_bat_dau": int(min(cac_nam_mua)),
                "nam_ket_thuc": int(max(cac_nam_mua))
            }
        },
        "chenh_lech_theo_gdp": {
            "don_vi": "diem_phan_tram",
            "trung_vi_chenh_lech_q4_q1": gia_tri_so(
                tom_tat_gdp.get("trung_vi_chenh_lech_diem_pt")
            ),
            "chenh_lech_dau_ky": gia_tri_so(
                tom_tat_gdp.get("chenh_lech_nam_dau_diem_pt")
            ),
            "chenh_lech_cuoi_ky": gia_tri_so(
                tom_tat_gdp.get("chenh_lech_nam_cuoi_diem_pt")
            ),
            "nam_chenh_lech_lon_nhat": gia_tri_nguyen(
                tom_tat_gdp.get("nam_chenh_lech_cao_nhat")
            ),
            "chenh_lech_lon_nhat": gia_tri_so(
                tom_tat_gdp.get("chenh_lech_cao_nhat_diem_pt")
            ),
            "nam_chenh_lech_nho_nhat": gia_tri_nguyen(
                tom_tat_gdp.get("nam_chenh_lech_thap_nhat")
            ),
            "chenh_lech_nho_nhat": gia_tri_so(
                tom_tat_gdp.get("chenh_lech_thap_nhat_diem_pt")
            ),
            "trung_vi_ty_trong_tai_tao_theo_nhom_pct": {
                f"Q{i + 1}": (
                    gia_tri_so(
                        bang_co_cau_gdp.loc[
                            bang_co_cau_gdp["gdp_tier"] == nhom,
                            "renewable_trung_vi_pct"
                        ].iloc[0]
                    )
                    if not bang_co_cau_gdp.loc[
                        bang_co_cau_gdp["gdp_tier"] == nhom
                    ].empty
                    else None
                )
                for i, nhom in enumerate(pt_gdp.nhan_nhom_gdp)
            }
        },
        "bien_dong_theo_nam": {
            "don_vi": "phan_tram_va_diem_phan_tram",
            "thuy_dien": {
                "ty_trong_dau_ky_pct": gia_tri_so(
                    nam_dau["ty_trong_thuy_dien_khu_vuc_pct"]
                ),
                "ty_trong_cuoi_ky_pct": gia_tri_so(
                    nam_cuoi["ty_trong_thuy_dien_khu_vuc_pct"]
                ),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_thuy_dien_khu_vuc_pct"]
                    - nam_dau["ty_trong_thuy_dien_khu_vuc_pct"]
                )
            },
            "gio": {
                "ty_trong_dau_ky_pct": gia_tri_so(
                    nam_dau["ty_trong_gio_khu_vuc_pct"]
                ),
                "ty_trong_cuoi_ky_pct": gia_tri_so(
                    nam_cuoi["ty_trong_gio_khu_vuc_pct"]
                ),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_gio_khu_vuc_pct"]
                    - nam_dau["ty_trong_gio_khu_vuc_pct"]
                )
            },
            "mat_troi": {
                "ty_trong_dau_ky_pct": gia_tri_so(
                    nam_dau["ty_trong_mat_troi_khu_vuc_pct"]
                ),
                "ty_trong_cuoi_ky_pct": gia_tri_so(
                    nam_cuoi["ty_trong_mat_troi_khu_vuc_pct"]
                ),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_mat_troi_khu_vuc_pct"]
                    - nam_dau["ty_trong_mat_troi_khu_vuc_pct"]
                )
            },
            "hoa_thach": {
                "ty_trong_dau_ky_pct": gia_tri_so(
                    nam_dau["ty_trong_hoa_thach_khu_vuc_pct"]
                ),
                "ty_trong_cuoi_ky_pct": gia_tri_so(
                    nam_cuoi["ty_trong_hoa_thach_khu_vuc_pct"]
                ),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_hoa_thach_khu_vuc_pct"]
                    - nam_dau["ty_trong_hoa_thach_khu_vuc_pct"]
                )
            }
        },
        "bien_dong_theo_mua": {
            "don_vi": "phan_tram",
            "ty_trong_theo_mua": ty_trong_theo_mua,
            "mua_tai_tao_cao_nhat": mua_cao_nhat,
            "mua_tai_tao_thap_nhat": mua_thap_nhat,
            "chenh_lech_tai_tao_cao_nhat_thap_nhat_diem_pt": gia_tri_so(
                tom_tat_mua.get("chenh_lech_tai_tao_giua_mua_diem_pt")
            )
        }
    }

    # Đọc các khóa metadata từ cau_hinh.yaml nếu có, nếu không dùng giá trị mặc định / hàm có sẵn
    nhom_val = str(cau_hinh.get("nhom", 24))
    thanh_vien_val = [
        str(tv) for tv in cau_hinh.get("thanh_vien", ["24280053", "24280070", "24280074", "24280092"])
    ]
    nguon_du_lieu_val = cau_hinh.get(
        "nguon_du_lieu",
        [
            {
                "ten": "Ember Yearly Electricity Generation",
                "loai": "csv",
                "duong_dan": duong_dan_tuong_doi(path_yearly),
            },
            {
                "ten": "Ember Monthly Electricity Generation",
                "loai": "csv",
                "duong_dan": duong_dan_tuong_doi(path_monthly),
            },
            {
                "ten": "World Bank GDP per capita, PPP (constant 2021 international $)",
                "loai": "json",
                "duong_dan": duong_dan_tuong_doi(path_wb),
            },
        ],
    )
    seed_val = int(cau_hinh.get("seed", 2026))
    phien_ban_python_val = str(cau_hinh.get("phien_ban_python", platform.python_version()))
    thoi_gian_chay_giay = round(time.perf_counter() - thoi_diem_bat_dau, 2)

    du_lieu_json_cuoi = {
        "nhom": nhom_val,
        "thanh_vien": thanh_vien_val,
        "cau_hoi": cau_hoi_nghien_cuu,
        "nguon_du_lieu": nguon_du_lieu_val,
        "so_dong_tho": so_dong_tho,
        "so_dong_sach": so_dong_sach,
        "thong_ke_lam_sach": thong_ke_tong_hop,
        "ket_qua": ket_qua_chi_tiet,
        "hinh": danh_sach_hinh_da_luu,
        "bang": danh_sach_bang_da_luu,
        "seed": seed_val,
        "phien_ban_python": phien_ban_python_val,
        "thoi_gian_chay_giay": thoi_gian_chay_giay,
    }

    # =========================================================
    # 10. XUẤT FILE JSON
    # =========================================================

    duong_dan_json = PROJECT_ROOT / cfg_duong_dan.get(
        "tom_tat", "ket_qua/tom_tat.json"
    )
    duong_dan_json.parent.mkdir(parents=True, exist_ok=True)

    with open(
        duong_dan_json,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            du_lieu_json_cuoi,
            f,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
            default=chuyen_json
        )

    # =========================================================
    # 11. IN KẾT QUẢ
    # =========================================================

    print("\n" + "=" * 60)
    print("HOÀN THÀNH PHÂN TÍCH")
    print("=" * 60)

    print(f"Phạm vi GDP: {min(cac_nam_gdp)}-{max(cac_nam_gdp)}")
    print(f"Phạm vi năm: {min(cac_nam_nam)}-{max(cac_nam_nam)}")
    print(f"Phạm vi mùa: {min(cac_nam_mua)}-{max(cac_nam_mua)}")

    print(
        "\nTrung vị chênh lệch Q4-Q1:",
        du_lieu_json_cuoi["ket_qua"]["chenh_lech_theo_gdp"]["trung_vi_chenh_lech_q4_q1"],
        "điểm phần trăm"
    )
    print(f"Thời gian chạy: {thoi_gian_chay_giay} giây")
    print(f"\nFile JSON: {duong_dan_json}")

    return du_lieu_json_cuoi


# =============================================================
# 12. CHẠY CHƯƠNG TRÌNH
# =============================================================

if __name__ == "__main__":
    main()