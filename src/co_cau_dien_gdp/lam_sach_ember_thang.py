"""Lam sach va chuan hoa du lieu Ember Monthly theo cau hinh YAML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot
from .nap import BoNapEmberCsv

NHAT_KY = logging.getLogger(__name__)


def _lay_cot_dau_ra_tu_cau_hinh(cau_hinh: dict[str, Any]) -> list[str]:
    """Lay danh sach cot dau ra chuan bat buoc tu cau_hinh['cot']['ember_thang_dau_ra']."""
    muc_cot = cau_hinh.get("cot")
    cot_dau_ra = (
        muc_cot.get("ember_thang_dau_ra") if isinstance(muc_cot, dict) else None
    )
    if not isinstance(cot_dau_ra, list) or not cot_dau_ra:
        raise LoiDinhDangDuLieu(
            "Thieu danh sach 'cot.ember_thang_dau_ra' trong cau hinh."
        )
    return [str(c).strip() for c in cot_dau_ra]


def loc_quoc_gia_va_nguon_thanh_phan(
    df: pd.DataFrame,
    cau_hinh: dict[str, Any],
) -> pd.DataFrame:
    """Loc dung loai vung quoc gia va nguon phat dien thanh phan theo cau_hinh.yaml.

    Tham so:
        df: Bang du lieu Ember Monthly tho.
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.

    Tra ve:
        Bang DataFrame sau khi loc vung quoc gia va nguon thanh phan.

    Ngoai le:
        LoiDinhDangDuLieu: Khi thieu muc 'doc_du_lieu' hoac khoa bat buoc.
    """
    doc_cfg = cau_hinh.get("doc_du_lieu")
    if not isinstance(doc_cfg, dict) or "ember_area_type_giu" not in doc_cfg:
        raise LoiDinhDangDuLieu(
            "Thieu 'doc_du_lieu.ember_area_type_giu' trong cau hinh."
        )

    area_giu = str(doc_cfg["ember_area_type_giu"]).strip()
    chi_lay_thanh_phan = bool(doc_cfg.get("ember_chi_lay_nguon_thanh_phan", True))

    ket_qua = df[df["Area type"].astype(str).str.strip() == area_giu].copy()
    if chi_lay_thanh_phan and "Is aggregated source" in ket_qua.columns:
        agg_bool = (
            ket_qua["Is aggregated source"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1"})
        )
        # Ember gan Hard coal la Is aggregated=True, can giu lai de khong mat than da
        la_hard_coal = (
            ket_qua["Electricity source"].astype(str).str.strip().str.lower()
            == "hard coal"
        )
        ket_qua = ket_qua[(~agg_bool) | la_hard_coal].copy()

    NHAT_KY.debug(
        "Loc vung '%s' va thanh phan xong: con %d dong.",
        area_giu,
        len(ket_qua),
    )
    return ket_qua


def kiem_tra_cot_ember_thang(df: pd.DataFrame, cau_hinh: dict[str, Any]) -> None:
    """Kiem tra du lieu khong rong va co du cac cot goc theo cau_hinh.yaml.

    Tham so:
        df: Bang du lieu Ember Monthly dau vao.
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu dau vao rong.
        LoiDinhDangDuLieu: Khi thieu danh sach 'cot.ember_thang_goc' trong cau hinh.
        LoiThieuCot: Khi bang du lieu thieu mot hoac nhieu cot bat buoc.
    """
    if df.empty:
        raise LoiDuLieuRong("Bang du lieu Ember Monthly rong.")

    muc_cot = cau_hinh.get("cot")
    cot_bat_buoc = (
        muc_cot.get("ember_thang_goc") if isinstance(muc_cot, dict) else None
    )
    if not isinstance(cot_bat_buoc, list) or not cot_bat_buoc:
        raise LoiDinhDangDuLieu(
            "Thieu danh sach 'cot.ember_thang_goc' trong cau hinh."
        )

    cot_thieu = [c for c in cot_bat_buoc if c not in df.columns]
    if cot_thieu:
        raise LoiThieuCot(f"Thieu cac cot Ember Monthly bat buoc: {cot_thieu}")


def chuan_hoa_cot_va_kieu(df: pd.DataFrame) -> pd.DataFrame:
    """Doi ten cot, chuan hoa ma ISO3 viet hoa 3 ky tu va ep kieu san luong.

    Tham so:
        df: Bang du lieu Ember Monthly sau khi loc vung va nguon thanh phan.

    Tra ve:
        Bang DataFrame da chuan hoa ten cot, ma ISO3 va kieu so san luong.

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    doi_ten = {
        "Area": "country",
        "ISO 3 code": "iso3",
        "Date": "date",
        "Electricity source": "source",
        "Generation (TWh)": "generation_twh",
    }
    ket_qua = df.rename(columns=doi_ten).copy()

    # Giu nguyen NA thay vi bien thanh chuoi "nan"/"none" khi ep string
    for cot_chuoi in ("country", "iso3", "source"):
        ket_qua[cot_chuoi] = (
            ket_qua[cot_chuoi]
            .where(ket_qua[cot_chuoi].notna())
            .astype("string")
            .str.strip()
        )
        ket_qua.loc[ket_qua[cot_chuoi] == "", cot_chuoi] = pd.NA

    ket_qua["iso3"] = ket_qua["iso3"].str.upper()
    ket_qua = ket_qua[ket_qua["iso3"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    ket_qua["generation_twh"] = pd.to_numeric(ket_qua["generation_twh"], errors="coerce")
    ket_qua = ket_qua.dropna(
        subset=["country", "iso3", "date", "source", "generation_twh"]
    ).copy()

    NHAT_KY.debug("Chuan hoa cot va kieu xong: con %d dong.", len(ket_qua))
    return ket_qua


def chuan_hoa_nguon_va_gop(
    df: pd.DataFrame,
    cau_hinh: dict[str, Any],
    thong_ke_trung: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Chuan hoa ten nguon dien theo cau_hinh.yaml va cong gop san luong.

    Tham so:
        df: Bang du lieu da chuan hoa cot va kieu.
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.
        thong_ke_trung: Tu dien tuy chon de ghi nhan so ban ghi trung khoa goc.

    Tra ve:
        Bang DataFrame da chuan hoa ten nguon va gop theo (country, iso3, date, source).

    Ngoai le:
        LoiDinhDangDuLieu: Khi thieu 'phan_tich.chuan_hoa_nguon' trong cau hinh.
    """
    phan_tich = cau_hinh.get("phan_tich")
    bang_nguon_goc = (
        phan_tich.get("chuan_hoa_nguon") if isinstance(phan_tich, dict) else None
    )
    if not isinstance(bang_nguon_goc, dict) or not bang_nguon_goc:
        raise LoiDinhDangDuLieu(
            "Thieu muc 'phan_tich.chuan_hoa_nguon' trong cau hinh."
        )

    bang_anh_xa = {
        str(k).strip().lower(): str(v).strip() for k, v in bang_nguon_goc.items()
    }
    ket_qua = df.copy()
    ket_qua["source"] = ket_qua["source"].astype("string").str.strip().str.lower()

    # Dem va loai ban ghi trung khoa goc truoc khi map va cong gop Onshore/Offshore
    so_trung_khoa = int(ket_qua.duplicated(subset=["iso3", "date", "source"]).sum())
    if thong_ke_trung is not None:
        thong_ke_trung["so_trung_khoa"] = so_trung_khoa

    ket_qua = ket_qua.drop_duplicates(subset=["iso3", "date", "source"], keep="first")
    ket_qua["source"] = ket_qua["source"].map(bang_anh_xa)
    ket_qua = ket_qua.dropna(subset=["source"]).copy()

    tong_hop = ket_qua.groupby(
        ["country", "iso3", "date", "source"],
        as_index=False,
    )["generation_twh"].sum()
    NHAT_KY.debug(
        "Chuan hoa va gop nguon xong (loai %d trung khoa): con %d dong.",
        so_trung_khoa,
        len(tong_hop),
    )
    return tong_hop


def trich_xuat_thoi_gian_va_mua(
    df: pd.DataFrame,
    cau_hinh: dict[str, Any],
) -> pd.DataFrame:
    """Chuan hoa ngay thang, loc nam theo cau hinh va gan mua cho tung thang.

    Tham so:
        df: Bang du lieu da chuan hoa va gop nguon.
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.

    Tra ve:
        Bang DataFrame co them cac cot date, year, month va season.

    Ngoai le:
        LoiDinhDangDuLieu: Khi thieu tham so nam hoac bang mua trong 'phan_tich'.
    """
    phan_tich_cfg = cau_hinh.get("phan_tich")
    if not isinstance(phan_tich_cfg, dict):
        raise LoiDinhDangDuLieu("Thieu muc 'phan_tich' trong cau hinh.")
    if (
        "nam_bat_dau_theo_thang" not in phan_tich_cfg
        or "nam_ket_thuc" not in phan_tich_cfg
        or "mua" not in phan_tich_cfg
    ):
        raise LoiDinhDangDuLieu(
            "Thieu 'nam_bat_dau_theo_thang', 'nam_ket_thuc' hoac 'mua' trong 'phan_tich'."
        )

    nam_min = int(phan_tich_cfg["nam_bat_dau_theo_thang"])
    nam_max = int(phan_tich_cfg["nam_ket_thuc"])
    bang_mua = {str(k).strip(): str(v).strip() for k, v in phan_tich_cfg["mua"].items()}

    ket_qua = df.copy()
    dt = pd.to_datetime(ket_qua["date"], errors="coerce")
    ket_qua = ket_qua[dt.notna()].copy()
    dt = dt.loc[ket_qua.index]

    ket_qua["date"] = dt.dt.strftime("%Y-%m-%d")
    ket_qua["year"] = dt.dt.year.astype(int)
    ket_qua["month"] = dt.dt.month.astype(int)
    ket_qua = ket_qua[
        (ket_qua["year"] >= nam_min) & (ket_qua["year"] <= nam_max)
    ].copy()
    ket_qua["season"] = ket_qua["month"].astype(str).map(bang_mua)

    NHAT_KY.debug(
        "Trich xuat thoi gian va gan mua (%d-%d) xong: con %d dong.",
        nam_min,
        nam_max,
        len(ket_qua),
    )
    return ket_qua


def kiem_tra_bat_thuong_san_luong(
    df: pd.DataFrame,
    so_trung_khoa: int = 0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Thong ke bat thuong va xu ly gia tri am o nguon khong phai net_imports.

    Tham so:
        df: Bang du lieu sau khi trich xuat thoi gian va gan mua.
        so_trung_khoa: So ban ghi trung khoa goc da ghi nhan truoc khi gop.

    Tra ve:
        Bo hai gom (bang_sau_loc_am, tu_dien_thong_ke).

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    so_dong_dau = len(df)
    so_trung_sau_gop = int(df.duplicated(subset=["iso3", "date", "source"]).sum())
    tong_trung_khoa = so_trung_khoa + so_trung_sau_gop

    am_khong_phai_net_imports = (df["source"] != "net_imports") & (
        df["generation_twh"] < 0
    )
    so_am_bat_thuong = int(am_khong_phai_net_imports.sum())
    so_am_net_imports = int(
        ((df["source"] == "net_imports") & (df["generation_twh"] < 0)).sum()
    )

    if so_am_bat_thuong > 0:
        NHAT_KY.warning(
            "Phat hien va loai %d dong san luong am bat thuong (khong phai net_imports).",
            so_am_bat_thuong,
        )

    ket_qua = df[~am_khong_phai_net_imports].copy()
    thong_ke = {
        "so_dong_truoc_loc_am": so_dong_dau,
        "so_dong_sau_loc_am": len(ket_qua),
        "so_trung_khoa": tong_trung_khoa,
        "so_am_bat_thuong_da_loai": so_am_bat_thuong,
        "so_am_net_imports_giu_lai": so_am_net_imports,
    }
    return ket_qua, thong_ke


def lam_sach_ember_thang(
    df: pd.DataFrame,
    cau_hinh: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Chay toan bo quy trinh lam sach Ember Monthly va tra ve bang chuan + thong ke.

    Tham so:
        df: Bang du lieu Ember Monthly tho.
        cau_hinh: Tu dien cau hinh doc tu cau_hinh.yaml.

    Tra ve:
        Bo hai gom (bang_da_lam_sach, tu_dien_thong_ke).

    Ngoai le:
        LoiDuLieuRong: Khi du lieu dau vao hoac sau lam sach bi rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi cau hinh thieu tham so bat buoc.
    """
    NHAT_KY.info("Bat dau lam sach du lieu Ember Monthly (%d dong vao).", len(df))
    kiem_tra_cot_ember_thang(df, cau_hinh)
    danh_sach_cot_ra = _lay_cot_dau_ra_tu_cau_hinh(cau_hinh)

    thong_ke_trung: dict[str, int] = {"so_trung_khoa": 0}
    buoc_1 = loc_quoc_gia_va_nguon_thanh_phan(df, cau_hinh)
    buoc_2 = chuan_hoa_cot_va_kieu(buoc_1)
    buoc_3 = chuan_hoa_nguon_va_gop(buoc_2, cau_hinh, thong_ke_trung=thong_ke_trung)
    buoc_4 = trich_xuat_thoi_gian_va_mua(buoc_3, cau_hinh)
    buoc_5, thong_ke = kiem_tra_bat_thuong_san_luong(
        buoc_4,
        so_trung_khoa=thong_ke_trung["so_trung_khoa"],
    )

    ket_qua = (
        buoc_5.sort_values(["iso3", "date", "source"])
        .reset_index(drop=True)[danh_sach_cot_ra]
    )
    if ket_qua.empty:
        raise LoiDuLieuRong("Du lieu Ember Monthly sau khi lam sach bi rong.")

    NHAT_KY.info(
        "Hoan tat lam sach Ember Monthly: %d dong ra, trung=%d, loai %d dong am bat thuong.",
        len(ket_qua),
        thong_ke["so_trung_khoa"],
        thong_ke["so_am_bat_thuong_da_loai"],
    )
    return ket_qua, thong_ke


class BoLamSachEmberThang:
    """Lop dong goi quy trinh lam sach du lieu Ember Monthly theo cau hinh YAML.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien cau hinh YAML.

    Tra ve:
        Doi tuong BoLamSachEmberThang.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh khong phai QuanLyCauHinh hoac dict.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach voi cau hinh duoc tiem vao.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi kieu cau hinh khong hop le.
        """
        if isinstance(cau_hinh, QuanLyCauHinh):
            self._quan_ly_cau_hinh: QuanLyCauHinh | None = cau_hinh
            self._cau_hinh: dict[str, Any] = cau_hinh.du_lieu
        elif isinstance(cau_hinh, dict):
            self._quan_ly_cau_hinh = None
            self._cau_hinh = cau_hinh
        else:
            raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh hoac dict.")

        self._thong_ke_gan_nhat: dict[str, int] = {}

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = "cau_hinh.yaml",
    ) -> BoLamSachEmberThang:
        """Tao BoLamSachEmberThang bang cach doc tep cau_hinh.yaml qua QuanLyCauHinh.

        Tham so:
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong BoLamSachEmberThang da gan QuanLyCauHinh.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
        """
        return cls(cau_hinh=QuanLyCauHinh(duong_dan))

    @property
    def thong_ke_gan_nhat(self) -> dict[str, int]:
        """Tra ve ban sao thong ke chi tiet cua lan lam sach gan nhat.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien thong ke chi tiet lan chay gan nhat.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._thong_ke_gan_nhat)

    def thong_ke(self) -> dict[str, int]:
        """Tra ve tu dien thong ke cua lan lam sach gan nhat.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien thong ke lan lam sach gan nhat.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._thong_ke_gan_nhat)

    def __repr__(self) -> str:
        """Tra ve chuoi bieu dien ngan gon cua BoLamSachEmberThang.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi mo ta BoLamSachEmberThang.

        Ngoai le:
            Khong phat ngoai le.
        """
        phan_tich = self._cau_hinh.get("phan_tich", {})
        nam_dau = phan_tich.get("nam_bat_dau_theo_thang") if isinstance(phan_tich, dict) else None
        nam_cuoi = phan_tich.get("nam_ket_thuc") if isinstance(phan_tich, dict) else None
        return f"BoLamSachEmberThang(nam_bat_dau={nam_dau}, nam_ket_thuc={nam_cuoi})"

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BoLamSachEmberThang theo cau hinh noi bo.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung du lieu cau hinh.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return self._cau_hinh == doi_tuong_khac._cau_hinh

    def lam_sach(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lam sach bang Ember Monthly va tra ve DataFrame moi (khong ghi tep).

        Tham so:
            df: Bang du lieu Ember Monthly tho.

        Tra ve:
            Bang DataFrame sach gom cac cot theo cau_hinh.yaml.

        Ngoai le:
            LoiDuLieuRong: Khi du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi thieu khoa cau hinh bat buoc.
        """
        df_sach, tk = lam_sach_ember_thang(df, self._cau_hinh)
        self._thong_ke_gan_nhat = tk
        return df_sach

    def luu_du_lieu(
        self,
        df_sach: pd.DataFrame,
        duong_dan_ra: str | Path | None = None,
    ) -> Path:
        """Luu bang Ember Monthly da lam sach ra tep CSV trong thu muc interim.

        Tham so:
            df_sach: Bang du lieu da lam sach.
            duong_dan_ra: Duong dan tep dich; neu None se luu vao
                `<interim>/ember_monthly_clean.csv`.

        Tra ve:
            Doi tuong Path tro toi tep CSV vua luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu can luu bi rong.
            LoiThieuCot: Khi bang dau ra thieu cot theo cau hinh.
            LoiDinhDangDuLieu: Khi thieu cau hinh duong dan interim.
        """
        if df_sach.empty:
            raise LoiDuLieuRong("Khong the luu bang Ember Monthly sach bi rong.")

        cot_chuan = _lay_cot_dau_ra_tu_cau_hinh(self._cau_hinh)
        cot_thieu = [cot for cot in cot_chuan if cot not in df_sach.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang dau ra thieu cac cot chuan: {', '.join(cot_thieu)}."
            )

        if duong_dan_ra is None:
            if self._quan_ly_cau_hinh is not None:
                thu_muc_interim = self._quan_ly_cau_hinh.duong_dan("interim")
            else:
                duong_dan_cfg = self._cau_hinh.get("duong_dan")
                if not isinstance(duong_dan_cfg, dict) or "interim" not in duong_dan_cfg:
                    raise LoiDinhDangDuLieu(
                        "Thieu 'duong_dan.interim' trong cau hinh."
                    )
                thu_muc_interim = Path(duong_dan_cfg["interim"])
            dich = Path(thu_muc_interim) / "ember_monthly_clean.csv"
        else:
            dich = Path(duong_dan_ra)

        dich.parent.mkdir(parents=True, exist_ok=True)
        df_sach.to_csv(dich, index=False, encoding="utf-8")
        NHAT_KY.info(
            "Da luu du lieu Ember Monthly sach tai '%s' (%d dong).",
            dich,
            len(df_sach),
        )
        return dich


def chay_lam_sach_ember_thang(
    duong_dan_cau_hinh: str | Path = "cau_hinh.yaml",
) -> Path:
    """Doc cau hinh, nap du lieu Ember Monthly tho, lam sach va luu ra interim.

    Tham so:
        duong_dan_cau_hinh: Duong dan toi tep cau_hinh.yaml.

    Tra ve:
        Doi tuong Path tro toi tep ember_monthly_clean.csv da luu.

    Ngoai le:
        CauHinhError: Khi tep cau hinh khong hop le.
        LoiDinhDangDuLieu: Khi thieu cau hinh duong dan/tep du lieu.
        LoiDuLieuRong: Khi du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
    """
    NHAT_KY.info("Doc cau hinh tu '%s' de chay lam sach Ember Monthly.", duong_dan_cau_hinh)
    ql = QuanLyCauHinh(duong_dan_cau_hinh)
    cfg = ql.du_lieu

    tep_du_lieu = cfg.get("tep_du_lieu")
    if not isinstance(tep_du_lieu, dict) or "san_luong_dien_theo_thang" not in tep_du_lieu:
        raise LoiDinhDangDuLieu(
            "Thieu 'tep_du_lieu.san_luong_dien_theo_thang' trong cau hinh."
        )

    tep_nguon = ql.duong_dan("raw") / str(tep_du_lieu["san_luong_dien_theo_thang"])
    NHAT_KY.info("Nap du lieu Ember Monthly tho tu '%s'.", tep_nguon)
    df_tho = BoNapEmberCsv(tep_nguon).nap()

    bo_lam_sach = BoLamSachEmberThang(cau_hinh=ql)
    df_sach = bo_lam_sach.lam_sach(df_tho)
    return bo_lam_sach.luu_du_lieu(df_sach)