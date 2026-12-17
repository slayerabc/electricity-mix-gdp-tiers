"""Diem vao duy nhat chay quy trinh phan tich co cau dien va GDP PPP."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any
import unicodedata

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.co_cau_dien_gdp.bieu_do import (  # noqa: E402
    ve_bieu_do_gdp,
    ve_bieu_do_mua,
    ve_bieu_do_nam,
)
from src.co_cau_dien_gdp.cau_hinh import CauHinhError, QuanLyCauHinh  # noqa: E402
from src.co_cau_dien_gdp.lam_sach import (  # noqa: E402
    BoLamSachEmberNam,
    BoLamSachEmberThang,
    BoLamSachWorldBank,
    thong_ke_lam_sach,
)
from src.co_cau_dien_gdp.lop_co_so import LoiDuLieu  # noqa: E402
from src.co_cau_dien_gdp.nap import BoNapWorldBankApi, nap_du_lieu  # noqa: E402
from src.co_cau_dien_gdp.phan_tich import (  # noqa: E402
    PhanTichNhomGdp,
    PhanTichTheoMua,
    PhanTichXuHuongNam,
    TongHopDienGdp,
)

NHAT_KY = logging.getLogger("co_cau_dien_gdp.chay")
CAC_GIAI_DOAN = ("nap", "lam-sach", "phan-tich", "bieu-do", "tat-ca")


def thiet_lap_nhat_ky(tep_log: Path) -> None:
    """Cau hinh ghi nhat ky chi tiet ra tep ket_qua/nhat_ky.log.

    Tham so:
        tep_log: Duong dan toi tep nhat ky dau ra.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    tep_log.parent.mkdir(parents=True, exist_ok=True)
    bo_dinh_dang = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    goc = logging.getLogger()
    goc.setLevel(logging.INFO)
    goc.handlers.clear()

    ghi_tep = logging.FileHandler(tep_log, mode="w", encoding="utf-8")
    ghi_tep.setFormatter(bo_dinh_dang)
    goc.addHandler(ghi_tep)


def gia_tri_so(gia_tri: Any) -> float | None:
    """Chuyen gia tri sang float lam tron 2 chu so; NaN hoac Inf tra ve None.

    Tham so:
        gia_tri: Gia tri so dau vao can chuyen doi.

    Tra ve:
        So thuc da lam tron hoac None neu thieu/khong huu han.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    if gia_tri is None or pd.isna(gia_tri):
        return None
    so = float(gia_tri)
    if not np.isfinite(so):
        return None
    return round(so, 2)


def gia_tri_nguyen(gia_tri: Any) -> int | None:
    """Chuyen gia tri sang int Python; thieu tra ve None.

    Tham so:
        gia_tri: Gia tri dau vao can ep kieu nguyen.

    Tra ve:
        So nguyen hoac None neu bi thieu.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    if gia_tri is None or pd.isna(gia_tri):
        return None
    return int(gia_tri)


def chuan_hoa_ten_mua(ten: Any) -> str:
    """Bo dau tieng Viet va dua ten mua ve chu thuong.

    Tham so:
        ten: Chuoi ten mua can chuan hoa.

    Tra ve:
        Chuoi khong dau da cat khoang trang va viet thuong.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    chuoi = unicodedata.normalize("NFD", str(ten))
    khong_dau = "".join(c for c in chuoi if unicodedata.category(c) != "Mn")
    return khong_dau.strip().lower()


def xac_dinh_khoa_mua(ten_mua: Any) -> str | None:
    """Anh xa ten mua sang khoa chuan trong JSON (xuan/ha/thu/dong).

    Tham so:
        ten_mua: Ten mua dang tieng Anh hoac tieng Viet.

    Tra ve:
        Chuoi khoa mua hoac None neu khong nhan dien duoc.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    ten = chuan_hoa_ten_mua(ten_mua).removeprefix("mua ").strip()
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


def chuyen_json(gia_tri: Any) -> Any:
    """Chuyen doi kieu NumPy/Pandas sang kieu JSON chuan.

    Tham so:
        gia_tri: Doi tuong can chuyen doi khi ghi JSON.

    Tra ve:
        Gia tri tuong thich JSON.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    if gia_tri is None or pd.isna(gia_tri):
        return None
    if isinstance(gia_tri, np.integer):
        return int(gia_tri)
    if isinstance(gia_tri, np.floating):
        return gia_tri_so(gia_tri)
    if isinstance(gia_tri, np.bool_):
        return bool(gia_tri)
    if isinstance(gia_tri, pd.Timestamp):
        return gia_tri.isoformat()
    return gia_tri


def duong_dan_tuong_doi(duong_dan: Path) -> str:
    """Chuyen duong dan ve chuoi tuong doi theo thu muc goc du an.

    Tham so:
        duong_dan: Doi tuong Path can chuyen doi.

    Tra ve:
        Chuoi duong dan tuong doi chuan POSIX.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    try:
        return duong_dan.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(duong_dan).as_posix()


def luu_bang_csv(
    bang: pd.DataFrame | None,
    ten_tep: str,
    thu_muc_bang: Path,
) -> Path | None:
    """Luu DataFrame thanh tep CSV UTF-8 trong thu muc bang ket qua.

    Tham so:
        bang: Bang DataFrame can luu.
        ten_tep: Ten tep CSV dich.
        thu_muc_bang: Thu muc chua cac bang dau ra.

    Tra ve:
        Duong dan tep da luu hoac None neu bang rong.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    if bang is None or bang.empty:
        NHAT_KY.warning("Bang '%s' bi rong, bo qua buoc luu CSV.", ten_tep)
        return None
    thu_muc_bang.mkdir(parents=True, exist_ok=True)
    tep = thu_muc_bang / ten_tep
    bang.to_csv(tep, index=False, encoding="utf-8")
    NHAT_KY.info("Da luu bang '%s' (%d dong).", duong_dan_tuong_doi(tep), len(bang))
    return tep


def chay_giai_doan_nap(
    cau_hinh: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Nap ba nguon du lieu tho Ember Yearly, Ember Monthly va World Bank.

    Tham so:
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.

    Tra ve:
        Tuple gom (df_yearly, df_monthly, df_wb, tu dien duong dan nguon).

    Ngoai le:
        LoiDuLieu: Khi tep khong ton tai, sai dinh dang hoac API loi.
    """
    cfg_dd = cau_hinh.get("duong_dan", {})
    cfg_tep = cau_hinh.get("tep_du_lieu", {})
    cfg_wb = cau_hinh.get("world_bank_api", {})

    raw_dir = PROJECT_ROOT / str(cfg_dd.get("raw", "data/raw"))
    path_yearly = raw_dir / str(
        cfg_tep.get("san_luong_dien_theo_nam", "release_generation_yearly_lower.csv")
    )
    path_monthly = raw_dir / str(
        cfg_tep.get("san_luong_dien_theo_thang", "release_generation_monthly_lower.csv")
    )
    path_wb = PROJECT_ROOT / str(
        cfg_wb.get("duong_dan_bo_dem", "data/external/world_bank_gdp_ppp.json")
    )

    if not path_wb.exists():
        NHAT_KY.info(
            "Chua co bo dem World Bank tai '%s', thu tai tu API.",
            duong_dan_tuong_doi(path_wb),
        )
        cfg_wb_abs = dict(cau_hinh)
        wb_copy = dict(cfg_wb)
        wb_copy["duong_dan_bo_dem"] = str(path_wb)
        cfg_wb_abs["world_bank_api"] = wb_copy
        BoNapWorldBankApi.tu_cau_hinh(cfg_wb_abs).tai_va_luu_bo_dem()

    df_yearly = nap_du_lieu(path_yearly)
    df_monthly = nap_du_lieu(path_monthly)
    df_wb = nap_du_lieu(path_wb)

    NHAT_KY.info(
        "Nap du lieu xong: yearly=%d dong, monthly=%d dong, world_bank=%d dong.",
        len(df_yearly),
        len(df_monthly),
        len(df_wb),
    )
    duong_dan = {
        "yearly": path_yearly,
        "monthly": path_monthly,
        "world_bank": path_wb,
    }
    return df_yearly, df_monthly, df_wb, duong_dan


def chay_giai_doan_lam_sach(
    cau_hinh: dict[str, Any],
    du_lieu_tho: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, int],
    int,
    int,
]:
    """Lam sach 3 bang du lieu, luu vao data/interim/ va ghi nhan thong ke.

    Tham so:
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.
        du_lieu_tho: Bo ba (yearly, monthly, wb) tho; neu None se tu nap lai.

    Tra ve:
        Tuple gom (df_y_sach, df_m_sach, df_wb_sach, thong_ke, dong_tho, dong_sach).

    Ngoai le:
        LoiDuLieu: Khi du lieu dau vao sai hoac rong sau lam sach.
    """
    if du_lieu_tho is None:
        df_y_tho, df_m_tho, df_wb_tho, _ = chay_giai_doan_nap(cau_hinh)
    else:
        df_y_tho, df_m_tho, df_wb_tho = du_lieu_tho

    interim_dir = PROJECT_ROOT / str(
        cau_hinh.get("duong_dan", {}).get("interim", "data/interim")
    )
    interim_dir.mkdir(parents=True, exist_ok=True)
    cfg_tep = cau_hinh.get("tep_du_lieu", {})

    bo_y = BoLamSachEmberNam(cau_hinh)
    bo_m = BoLamSachEmberThang(cau_hinh)
    bo_wb = BoLamSachWorldBank(cau_hinh)

    df_y_sach = bo_y.lam_sach(df_y_tho)
    df_m_sach = bo_m.lam_sach(df_m_tho)
    df_wb_sach = bo_wb.lam_sach(df_wb_tho)

    bo_y.luu_du_lieu(
        df_y_sach,
        interim_dir / str(cfg_tep.get("ember_nam_sach", "ember_yearly_clean.csv")),
    )
    bo_m.luu_du_lieu(
        df_m_sach,
        interim_dir / str(cfg_tep.get("ember_thang_sach", "ember_monthly_clean.csv")),
    )
    bo_wb.luu_du_lieu(
        df_wb_sach,
        interim_dir / str(cfg_tep.get("world_bank_sach", "world_bank_clean.csv")),
    )

    tk_y = thong_ke_lam_sach(df_y_tho, df_y_sach)
    tk_m = thong_ke_lam_sach(df_m_tho, df_m_sach)
    tk_wb = thong_ke_lam_sach(df_wb_tho, df_wb_sach)

    thong_ke = {
        "gia_tri_thieu": int(
            tk_y["gia_tri_thieu"] + tk_m["gia_tri_thieu"] + tk_wb["gia_tri_thieu"]
        ),
        "ban_ghi_trung": int(
            tk_y["ban_ghi_trung"] + tk_m["ban_ghi_trung"] + tk_wb["ban_ghi_trung"]
        ),
        "kieu_sai": int(tk_y["kieu_sai"] + tk_m["kieu_sai"] + tk_wb["kieu_sai"]),
        "danh_muc_chuan_hoa": int(
            tk_y["danh_muc_chuan_hoa"]
            + tk_m["danh_muc_chuan_hoa"]
            + tk_wb["danh_muc_chuan_hoa"]
        ),
    }

    so_dong_tho = int(len(df_y_tho) + len(df_m_tho) + len(df_wb_tho))
    so_dong_sach = int(len(df_y_sach) + len(df_m_sach) + len(df_wb_sach))
    NHAT_KY.info(
        "Lam sach xong: vao=%d dong, ra=%d dong, loai=%d dong "
        "(khu vuc/ngoai ky/nguon trung/thieu khoa).",
        so_dong_tho,
        so_dong_sach,
        so_dong_tho - so_dong_sach,
    )
    return df_y_sach, df_m_sach, df_wb_sach, thong_ke, so_dong_tho, so_dong_sach


def _doc_du_lieu_sach_tu_interim(
    cau_hinh: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Doc 3 tep CSV sach tu data/interim/ neu da ton tai day du."""
    interim_dir = PROJECT_ROOT / str(
        cau_hinh.get("duong_dan", {}).get("interim", "data/interim")
    )
    cfg_tep = cau_hinh.get("tep_du_lieu", {})
    tep_y = interim_dir / str(cfg_tep.get("ember_nam_sach", "ember_yearly_clean.csv"))
    tep_m = interim_dir / str(
        cfg_tep.get("ember_thang_sach", "ember_monthly_clean.csv")
    )
    tep_wb = interim_dir / str(cfg_tep.get("world_bank_sach", "world_bank_clean.csv"))
    if tep_y.is_file() and tep_m.is_file() and tep_wb.is_file():
        return (
            pd.read_csv(tep_y, encoding="utf-8"),
            pd.read_csv(tep_m, encoding="utf-8"),
            pd.read_csv(tep_wb, encoding="utf-8"),
        )
    return None


def chay_giai_doan_phan_tich(
    cau_hinh: dict[str, Any],
    du_lieu_sach: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Tong hop, ghep GDP, phan tich GDP/Nam/Mua va luu bang CSV ket qua.

    Tham so:
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.
        du_lieu_sach: Bo ba (y_sach, m_sach, wb_sach); neu None se doc interim hoac chay lam sach.

    Tra ve:
        Tu dien chua cac bang phan tich, tom tat va danh sach duong dan CSV da luu.

    Ngoai le:
        LoiDuLieu: Khi du lieu dau vao sai hoac rong.
    """
    if du_lieu_sach is None:
        tu_interim = _doc_du_lieu_sach_tu_interim(cau_hinh)
        if tu_interim is not None:
            df_y_sach, df_m_sach, df_wb_sach = tu_interim
        else:
            df_y_sach, df_m_sach, df_wb_sach, _, _, _ = chay_giai_doan_lam_sach(
                cau_hinh
            )
    else:
        df_y_sach, df_m_sach, df_wb_sach = du_lieu_sach

    cfg_dd = cau_hinh.get("duong_dan", {})
    processed_dir = PROJECT_ROOT / str(cfg_dd.get("processed", "data/processed"))
    bang_dir = PROJECT_ROOT / str(cfg_dd.get("bang", "ket_qua/bang"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    bang_dir.mkdir(parents=True, exist_ok=True)

    bo_th = TongHopDienGdp(
        df_monthly=df_m_sach,
        df_yearly=df_y_sach,
        df_world_bank=df_wb_sach,
        config=cau_hinh,
    )
    # Dung tu_du_lieu_thang=False de bao phu tron giai doan 2000-2025 cho Nam va GDP
    df_merged = bo_th.tong_hop(tu_du_lieu_thang=False)
    df_merged.to_csv(
        processed_dir / "du_lieu_tong_hop.csv", index=False, encoding="utf-8"
    )

    pt_gdp = PhanTichNhomGdp(df_gdp=df_merged, cau_hinh=cau_hinh)
    bang_trung_vi_gdp = pt_gdp.trung_vi_tai_tao_theo_nam()
    bang_chenh_lech_gdp = pt_gdp.chenh_lech_q4_q1_theo_nam()
    bang_co_cau_gdp = pt_gdp.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False)
    tom_tat_gdp = pt_gdp.phan_tich_bien_dong_chenh_lech()

    pt_nam = PhanTichXuHuongNam(df_nam=df_merged, cau_hinh=cau_hinh)
    bang_theo_nam = pt_nam.thong_ke_co_cau_theo_nam().sort_values("Year").reset_index(
        drop=True
    )
    bang_bien_dong_nam = pt_nam.tim_bien_dong_chu_y(bang_nam=bang_theo_nam)
    bang_quoc_gia = pt_nam.so_sanh_quoc_gia()
    bang_tieu_bieu = pt_nam.chon_quoc_gia_tieu_bieu(bang_quoc_gia)

    pt_mua = PhanTichTheoMua(bo_tong_hop=bo_th, config=cau_hinh)
    kq_mua = pt_mua.chay_phan_tich(df=df_m_sach, ghi_tep=False)
    bang_theo_mua = kq_mua["bang_theo_mua"]
    bang_theo_nam_mua = kq_mua["bang_theo_nam_mua"]
    tom_tat_mua = kq_mua["khac_biet"]

    cac_bang = {
        "du_lieu_tong_hop.csv": df_merged,
        "trung_vi_tai_tao_theo_nhom_gdp.csv": bang_trung_vi_gdp,
        "chenh_lech_q4_q1_theo_nam.csv": bang_chenh_lech_gdp,
        "co_cau_nguon_theo_nhom_gdp.csv": bang_co_cau_gdp,
        "co_cau_nguon_theo_nam.csv": bang_theo_nam,
        "bien_dong_nguon_theo_nam.csv": bang_bien_dong_nam,
        "so_sanh_quoc_gia.csv": bang_quoc_gia,
        "co_cau_nguon_theo_mua.csv": bang_theo_mua,
        "co_cau_nguon_theo_nam_mua.csv": bang_theo_nam_mua,
    }
    ds_bang: list[str] = []
    for ten_tep, bang in cac_bang.items():
        luu_path = luu_bang_csv(bang, ten_tep, bang_dir)
        if luu_path is not None:
            ds_bang.append(duong_dan_tuong_doi(luu_path))

    NHAT_KY.info("Phan tich xong: da luu %d bang ket qua.", len(ds_bang))
    return {
        "pt_gdp": pt_gdp,
        "bang_trung_vi_gdp": bang_trung_vi_gdp,
        "bang_chenh_lech_gdp": bang_chenh_lech_gdp,
        "bang_co_cau_gdp": bang_co_cau_gdp,
        "tom_tat_gdp": tom_tat_gdp,
        "bang_theo_nam": bang_theo_nam,
        "bang_tieu_bieu": bang_tieu_bieu,
        "bang_theo_mua": bang_theo_mua,
        "bang_theo_nam_mua": bang_theo_nam_mua,
        "tom_tat_mua": tom_tat_mua,
        "ds_bang": ds_bang,
    }


def chay_giai_doan_bieu_do(
    cau_hinh: dict[str, Any],
    kq_phan_tich: dict[str, Any] | None = None,
) -> list[str]:
    """Ve va luu tat ca bieu do PNG vao ket_qua/hinh/ (khong dung plt.show).

    Tham so:
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.
        kq_phan_tich: Ket qua tu chay_giai_doan_phan_tich; None se tu chay lai.

    Tra ve:
        Danh sach chuoi duong dan tuong doi toi cac tep PNG da luu.

    Ngoai le:
        LoiDuLieu: Khi du lieu ve bieu do khong hop le hoac rong.
    """
    kq = chay_giai_doan_phan_tich(cau_hinh) if kq_phan_tich is None else kq_phan_tich
    hinh_dir = PROJECT_ROOT / str(
        cau_hinh.get("duong_dan", {}).get("hinh", "ket_qua/hinh")
    )
    hinh_dir.mkdir(parents=True, exist_ok=True)

    anh_gdp = ve_bieu_do_gdp(
        bang_trung_vi=kq["bang_trung_vi_gdp"],
        bang_chenh_lech=kq["bang_chenh_lech_gdp"],
        bang_co_cau=kq["bang_co_cau_gdp"],
        thu_muc_ra=hinh_dir,
        cau_hinh=cau_hinh,
    )
    anh_nam = ve_bieu_do_nam(
        bang_nam=kq["bang_theo_nam"],
        bang_tieu_bieu=kq["bang_tieu_bieu"],
        thu_muc_ra=hinh_dir,
        cau_hinh=cau_hinh,
    )
    anh_mua = ve_bieu_do_mua(
        bang_theo_mua=kq["bang_theo_mua"],
        bang_theo_nam_mua=kq["bang_theo_nam_mua"],
        thu_muc_ra=hinh_dir,
        config=cau_hinh,
    )
    ds_hinh = [duong_dan_tuong_doi(p) for p in (anh_gdp + anh_nam + anh_mua)]
    NHAT_KY.info("Ve bieu do xong: %d tep PNG trong '%s'.", len(ds_hinh), hinh_dir)
    return ds_hinh


def ghi_tom_tat_json(
    cau_hinh: dict[str, Any],
    duong_dan_nguon: dict[str, Path],
    so_dong_tho: int,
    so_dong_sach: int,
    thong_ke: dict[str, int],
    kq_pt: dict[str, Any],
    ds_hinh: list[str],
    thoi_gian_giay: float,
) -> Path:
    """Tao va luu tep ket_qua/tom_tat.json ma hoa UTF-8 dung khuon Muc 5.4.

    Tham so:
        cau_hinh: Tu dien cau hinh YAML.
        duong_dan_nguon: Duong dan 3 nguon du lieu dau vao.
        so_dong_tho: Tong so dong tho truoc lam sach.
        so_dong_sach: Tong so dong sach sau lam sach.
        thong_ke: Tu dien 4 khoa thong ke lam sach.
        kq_pt: Ket qua tu chay_giai_doan_phan_tich.
        ds_hinh: Danh sach duong dan cac bieu do PNG.
        thoi_gian_giay: Tong thoi gian chay tinh bang giay.

    Tra ve:
        Duong dan Path tro toi tep tom_tat.json da luu.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    bang_co_cau_gdp = kq_pt["bang_co_cau_gdp"]
    tom_tat_gdp = kq_pt["tom_tat_gdp"]
    pt_gdp = kq_pt["pt_gdp"]
    bang_theo_nam = kq_pt["bang_theo_nam"]
    bang_theo_mua = kq_pt["bang_theo_mua"]
    bang_theo_nam_mua = kq_pt["bang_theo_nam_mua"]
    tom_tat_mua = kq_pt["tom_tat_mua"]

    nam_dau = bang_theo_nam.iloc[0]
    nam_cuoi = bang_theo_nam.iloc[-1]
    cac_nam_gdp = sorted(pt_gdp.du_lieu["Year"].dropna().unique())
    cac_nam_nam = sorted(bang_theo_nam["Year"].dropna().unique())
    cac_nam_mua = sorted(bang_theo_nam_mua["Year"].dropna().unique())

    anh_xa_cot = {
        "tai_tao": "Renewable Share",
        "thuy_dien": "Hydro Share",
        "gio": "Wind Share",
        "mat_troi": "Solar Share",
        "hoa_thach": "Fossil Share",
    }
    ty_trong_theo_mua: dict[str, dict[str, float | None]] = {}
    for _, dong in bang_theo_mua.iterrows():
        mua = xac_dinh_khoa_mua(dong["Season"])
        if mua is None:
            continue
        ty_trong_theo_mua[mua] = {
            ten: gia_tri_so(dong[cot])
            for ten, cot in anh_xa_cot.items()
            if cot in dong.index
        }

    mua_cao_raw = tom_tat_mua.get("mua_tai_tao_cao_nhat")
    mua_thap_raw = tom_tat_mua.get("mua_tai_tao_thap_nhat")
    mua_cao = xac_dinh_khoa_mua(mua_cao_raw) or mua_cao_raw
    mua_thap = xac_dinh_khoa_mua(mua_thap_raw) or mua_thap_raw

    trung_vi_nhom: dict[str, float | None] = {}
    for chi_so, nhom in enumerate(pt_gdp.nhan_nhom_gdp):
        loc = bang_co_cau_gdp.loc[
            bang_co_cau_gdp["gdp_tier"] == nhom, "renewable_trung_vi_pct"
        ]
        trung_vi_nhom[f"Q{chi_so + 1}"] = (
            None if loc.empty else gia_tri_so(loc.iloc[0])
        )

    cau_hoi = str(
        cau_hinh.get("cau_hoi")
        or (
            "Giai doan 2000-2025, ty trong dien tai tao trung vi chenh lech "
            "bao nhieu diem phan tram giua cac nhom quoc gia phan tang theo GDP "
            "binh quan dau nguoi (PPP, gia co dinh 2021), dong thoi co cau cac "
            "nguon phat dien chinh (thuy dien, gio, mat troi, hoa thach) bien "
            "dong ra sao theo nam va theo mua?"
        )
    )

    ket_qua_chi_tiet = {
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
            "trung_vi_ty_trong_tai_tao_theo_nhom_pct": trung_vi_nhom,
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
                ),
            },
            "gio": {
                "ty_trong_dau_ky_pct": gia_tri_so(nam_dau["ty_trong_gio_khu_vuc_pct"]),
                "ty_trong_cuoi_ky_pct": gia_tri_so(
                    nam_cuoi["ty_trong_gio_khu_vuc_pct"]
                ),
                "thay_doi_diem_pt": gia_tri_so(
                    nam_cuoi["ty_trong_gio_khu_vuc_pct"]
                    - nam_dau["ty_trong_gio_khu_vuc_pct"]
                ),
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
                ),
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
                ),
            },
        },
        "bien_dong_theo_mua": {
            "don_vi": "phan_tram",
            "ty_trong_theo_mua": ty_trong_theo_mua,
            "mua_tai_tao_cao_nhat": mua_cao,
            "mua_tai_tao_thap_nhat": mua_thap,
            "chenh_lech_tai_tao_cao_nhat_thap_nhat_diem_pt": gia_tri_so(
                tom_tat_mua.get("chenh_lech_tai_tao_giua_mua_diem_pt")
            ),
        },
    }

    noi_dung_json = {
        "nhom": str(cau_hinh.get("nhom", "24")),
        "thanh_vien": [
            str(tv)
            for tv in cau_hinh.get(
                "thanh_vien", ["24280053", "24280070", "24280074", "24280092"]
            )
        ],
        "cau_hoi": cau_hoi,
        "nguon_du_lieu": [
            {
                "ten": "Ember Yearly Electricity Generation",
                "loai": "csv",
                "duong_dan": duong_dan_tuong_doi(duong_dan_nguon["yearly"]),
            },
            {
                "ten": "Ember Monthly Electricity Generation",
                "loai": "csv",
                "duong_dan": duong_dan_tuong_doi(duong_dan_nguon["monthly"]),
            },
            {
                "ten": "World Bank GDP per capita, PPP (constant 2021 international $)",
                "loai": "json",
                "duong_dan": duong_dan_tuong_doi(duong_dan_nguon["world_bank"]),
            },
        ],
        "so_dong_tho": so_dong_tho,
        "so_dong_sach": so_dong_sach,
        "thong_ke_lam_sach": thong_ke,
        "ket_qua": ket_qua_chi_tiet,
        "hinh": ds_hinh,
        "bang": kq_pt["ds_bang"],
        "seed": int(cau_hinh.get("seed", 2026)),
        "phien_ban_python": platform.python_version(),
        "thoi_gian_chay_giay": round(thoi_gian_giay, 2),
    }

    duong_dan_json = PROJECT_ROOT / str(
        cau_hinh.get("duong_dan", {}).get("tom_tat", "ket_qua/tom_tat.json")
    )
    duong_dan_json.parent.mkdir(parents=True, exist_ok=True)
    with duong_dan_json.open("w", encoding="utf-8") as tep:
        json.dump(
            noi_dung_json,
            tep,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
            default=chuyen_json,
        )
    NHAT_KY.info("Da ghi tom tat JSON tai '%s'.", duong_dan_tuong_doi(duong_dan_json))
    return duong_dan_json


def phan_tich_tham_so(argv: list[str] | None = None) -> argparse.Namespace:
    """Phan tich tham so dong lenh cho chay.py bang argparse.

    Tham so:
        argv: Danh sach tham so tuy chon de phuc vu kiem thu.

    Tra ve:
        Doi tuong Namespace chua giai_doan va cau_hinh.

    Ngoai le:
        SystemExit: Khi nguoi dung truyen tham so khong hop le.
    """
    bo_doc = argparse.ArgumentParser(
        description="Chay quy trinh phan tich co cau dien va GDP PPP."
    )
    bo_doc.add_argument(
        "--giai-doan",
        choices=CAC_GIAI_DOAN,
        default="tat-ca",
        help="Chon giai doan can chay (nap, lam-sach, phan-tich, bieu-do, tat-ca).",
    )
    bo_doc.add_argument(
        "--cau-hinh",
        default="cau_hinh.yaml",
        help="Duong dan toi tep cau_hinh.yaml (mac dinh: cau_hinh.yaml).",
    )
    return bo_doc.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Ham dieu phoi chinh cua chuong trinh chay qua dong lenh.

    Tham so:
        argv: Danh sach tham so dong lenh tuy chon.

    Tra ve:
        Ma thoat chuong trinh (0 neu thanh cong, 1 neu co loi).

    Ngoai le:
        Khong de ngoai le tran ra man hinh duoi dang truy vet.
    """
    tham_so = phan_tich_tham_so(argv)
    bat_dau = time.perf_counter()

    try:
        tep_cfg = Path(tham_so.cau_hinh)
        if not tep_cfg.is_absolute():
            tep_cfg = PROJECT_ROOT / tep_cfg
        ql = QuanLyCauHinh(tep_cfg)
        cau_hinh = ql.du_lieu

        tep_log = PROJECT_ROOT / str(
            cau_hinh.get("duong_dan", {}).get("nhat_ky", "ket_qua/nhat_ky.log")
        )
        thiet_lap_nhat_ky(tep_log)
        np.random.seed(int(cau_hinh.get("seed", 2026)))
        NHAT_KY.info("Bat dau chay giai doan '%s'.", tham_so.giai_doan)

        if tham_so.giai_doan == "nap":
            chay_giai_doan_nap(cau_hinh)
            print("[xong] nap")
        elif tham_so.giai_doan == "lam-sach":
            chay_giai_doan_lam_sach(cau_hinh)
            print("[xong] lam-sach")
        elif tham_so.giai_doan == "phan-tich":
            chay_giai_doan_phan_tich(cau_hinh)
            print("[xong] phan-tich")
        elif tham_so.giai_doan == "bieu-do":
            chay_giai_doan_bieu_do(cau_hinh)
            print("[xong] bieu-do")
        else:
            df_y_tho, df_m_tho, df_wb_tho, dd_nguon = chay_giai_doan_nap(cau_hinh)
            print("[xong] nap")

            (
                df_y_sach,
                df_m_sach,
                df_wb_sach,
                thong_ke,
                so_dong_tho,
                so_dong_sach,
            ) = chay_giai_doan_lam_sach(
                cau_hinh, du_lieu_tho=(df_y_tho, df_m_tho, df_wb_tho)
            )
            print("[xong] lam-sach")

            kq_pt = chay_giai_doan_phan_tich(
                cau_hinh, du_lieu_sach=(df_y_sach, df_m_sach, df_wb_sach)
            )
            print("[xong] phan-tich")

            ds_hinh = chay_giai_doan_bieu_do(cau_hinh, kq_phan_tich=kq_pt)
            print("[xong] bieu-do")

            ghi_tom_tat_json(
                cau_hinh=cau_hinh,
                duong_dan_nguon=dd_nguon,
                so_dong_tho=so_dong_tho,
                so_dong_sach=so_dong_sach,
                thong_ke=thong_ke,
                kq_pt=kq_pt,
                ds_hinh=ds_hinh,
                thoi_gian_giay=time.perf_counter() - bat_dau,
            )
            print("[xong] tat-ca")

        return 0
    except (CauHinhError, LoiDuLieu, OSError, KeyError, ValueError) as exc:
        NHAT_KY.error("Chuong trinh dung do loi: %s", exc)
        sys.stderr.write(f"[loi] {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
