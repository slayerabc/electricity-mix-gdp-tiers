import pandas as pd
from src.co_cau_dien_gdp.lop_co_so import LoiDuLieuRong, LoiThieuCot
from pathlib import Path
from src.co_cau_dien_gdp.cau_hinh import QuanLyCauHinh

def loc_quoc_gia_va_nguon_thanh_phan(df: pd.DataFrame, cau_hinh: dict) -> pd.DataFrame:
    """Loc dung loai vung quoc gia va nguon phat dien thanh phan theo cau_hinh.yaml."""
    doc_cfg = cau_hinh["doc_du_lieu"]
    area_giu = doc_cfg["ember_area_type_giu"]
    chi_lay_thanh_phan = doc_cfg["ember_chi_lay_nguon_thanh_phan"]
    ket_qua = df[df["Area type"].astype(str).str.strip() == area_giu].copy()
    if chi_lay_thanh_phan:
        agg_bool = ket_qua["Is aggregated source"].astype(str).str.strip().str.lower().isin({"true", "1"})
        ket_qua = ket_qua[~agg_bool].copy()
    return ket_qua

def kiem_tra_cot_ember_thang(df: pd.DataFrame, cau_hinh: dict) -> None:
    """Kiem tra du lieu khong rong va co du cac cot goc theo cau_hinh.yaml."""
    if df.empty:
        raise LoiDuLieuRong("Bang du lieu Ember Monthly rong.")
    cot_bat_buoc = cau_hinh["cot"]["ember_thang_goc"]
    cot_thieu = [c for c in cot_bat_buoc if c not in df.columns]
    if cot_thieu:
        raise LoiThieuCot(f"Thieu cac cot Ember Monthly bat buoc: {cot_thieu}")

def chuan_hoa_cot_va_kieu(df: pd.DataFrame) -> pd.DataFrame:
    """Doi ten cot, chuan hoa ma ISO3 viet hoa 3 ky tu va ep kieu san luong."""
    doi_ten = {
        "Area": "country",
        "ISO 3 code": "iso3",
        "Date": "date",
        "Electricity source": "source",
        "Generation (TWh)": "generation_twh",
    }
    ket_qua = df.rename(columns=doi_ten).copy()
    ket_qua["country"] = ket_qua["country"].astype(str).str.strip()
    ket_qua["iso3"] = ket_qua["iso3"].astype(str).str.strip().str.upper()
    ket_qua = ket_qua[ket_qua["iso3"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    ket_qua["generation_twh"] = pd.to_numeric(ket_qua["generation_twh"], errors="coerce")
    ket_qua = ket_qua.dropna(subset=["country", "iso3", "date", "source", "generation_twh"]).copy()
    return ket_qua

def chuan_hoa_nguon_va_gop(df: pd.DataFrame, cau_hinh: dict) -> pd.DataFrame:
    """Chuan hoa ten nguon dien theo cau_hinh.yaml va cong gop san luong cung (country, iso3, date, source)."""
    bang_anh_xa = {
        str(k).strip().lower(): str(v).strip()
        for k, v in cau_hinh["phan_tich"]["chuan_hoa_nguon"].items()
    }
    ket_qua = df.copy()
    ket_qua["source"] = ket_qua["source"].astype(str).str.strip().str.lower().map(bang_anh_xa)
    ket_qua = ket_qua.dropna(subset=["source"]).copy()

    return ket_qua.groupby(
        ["country", "iso3", "date", "source"],
        as_index=False,
    )["generation_twh"].sum()

def trich_xuat_thoi_gian_va_mua(df: pd.DataFrame, cau_hinh: dict) -> pd.DataFrame:
    """Chuan hoa ngay thang, loc nam theo cau hinh va gan mua cho tung thang."""
    phan_tich_cfg = cau_hinh["phan_tich"]
    nam_min = int(phan_tich_cfg["nam_bat_dau_theo_thang"])
    nam_max = int(phan_tich_cfg["nam_ket_thuc"])
    bang_mua = {str(k): str(v) for k, v in phan_tich_cfg["mua"].items()}

    ket_qua = df.copy()
    dt = pd.to_datetime(ket_qua["date"], errors="coerce")
    ket_qua = ket_qua[dt.notna()].copy()
    dt = dt.loc[ket_qua.index]

    ket_qua["date"] = dt.dt.strftime("%Y-%m-%d")
    ket_qua["year"] = dt.dt.year.astype(int)
    ket_qua["month"] = dt.dt.month.astype(int)
    ket_qua = ket_qua[(ket_qua["year"] >= nam_min) & (ket_qua["year"] <= nam_max)].copy()
    ket_qua["season"] = ket_qua["month"].astype(str).map(bang_mua)
    return ket_qua

def kiem_tra_bat_thuong_san_luong(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Thong ke bat thuong va xu ly gia tri am khong hop le o cac nguon khong phai net_imports."""
    so_dong_dau = len(df)
    so_trung_khoa = int(df.duplicated(subset=["iso3", "date", "source"]).sum())

    am_khong_phai_net_imports = (df["source"] != "net_imports") & (df["generation_twh"] < 0)
    so_am_bat_thuong = int(am_khong_phai_net_imports.sum())
    so_am_net_imports = int(((df["source"] == "net_imports") & (df["generation_twh"] < 0)).sum())

    ket_qua = df[~am_khong_phai_net_imports].copy()
    thong_ke = {
        "so_dong_truoc_loc_am": so_dong_dau,
        "so_dong_sau_loc_am": len(ket_qua),
        "so_trung_khoa": so_trung_khoa,
        "so_am_bat_thuong_da_loai": so_am_bat_thuong,
        "so_am_net_imports_giu_lai": so_am_net_imports,
    }
    return ket_qua, thong_ke

COT_DAU_RA = [
    "country",
    "iso3",
    "date",
    "year",
    "month",
    "season",
    "source",
    "generation_twh",
]

def lam_sach_ember_thang(df: pd.DataFrame, cau_hinh: dict) -> tuple[pd.DataFrame, dict]:
    """Chay toan bo quy trinh lam sach Ember Monthly va tra ve bang chuan + bao cao thong ke."""
    kiem_tra_cot_ember_thang(df, cau_hinh)
    buoc_1 = loc_quoc_gia_va_nguon_thanh_phan(df, cau_hinh)
    buoc_2 = chuan_hoa_cot_va_kieu(buoc_1)
    buoc_3 = chuan_hoa_nguon_va_gop(buoc_2, cau_hinh)
    buoc_4 = trich_xuat_thoi_gian_va_mua(buoc_3, cau_hinh)
    buoc_5, thong_ke = kiem_tra_bat_thuong_san_luong(buoc_4)

    ket_qua = buoc_5.sort_values(["iso3", "date", "source"]).reset_index(drop=True)[COT_DAU_RA]
    if ket_qua.empty:
        raise LoiDuLieuRong("Du lieu Ember Monthly sau khi lam sach bi rong.")
    return ket_qua, thong_ke

def chay_lam_sach_ember_thang(duong_dan_cau_hinh: str | Path = "cau_hinh.yaml") -> Path:
    """Doc hinh, nap du lieu Ember Monthly tho, lam sach va luu ra data/interim/ember_monthly_clean.csv."""
    ql = QuanLyCauHinh(duong_dan_cau_hinh)
    cfg = ql.du_lieu
    tep_nguon = ql.duong_dan("raw") / cfg["tep_du_lieu"]["san_luong_dien_theo_thang"]
    df_tho = pd.read_csv(tep_nguon)

    df_sach, _ = lam_sach_ember_thang(df_tho, cfg)
    thu_muc_interim = ql.duong_dan("interim")
    thu_muc_interim.mkdir(parents=True, exist_ok=True)
    tep_dich = thu_muc_interim / "ember_monthly_clean.csv"
    df_sach.to_csv(tep_dich, index=False, encoding="utf-8")
    return tep_dich