"""Lam sach, chuan hoa va phan tang du lieu GDP PPP World Bank theo cau hinh YAML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot

NHAT_KY = logging.getLogger(__name__)

COT_CHUAN_TRUOC_PHAN_TANG = [
    "country",
    "iso3",
    "year",
    "gdp_per_capita_ppp_2021",
]
COT_DAU_RA_CHUAN = [
    "country",
    "iso3",
    "year",
    "gdp_per_capita_ppp_2021",
    "gdp_tier",
]
COT_BAT_BUOC_MAC_DINH = [
    "countryiso3code",
    "country_name",
    "indicator_id",
    "date",
    "value",
]
NHAN_NHOM_GDP_MAC_DINH = [
    "Q1_thap",
    "Q2_trung_binh_thap",
    "Q3_trung_binh_cao",
    "Q4_cao",
]


def _lam_sach_chuoi(cot: pd.Series) -> pd.Series:
    """Cat khoang trang hai dau va doi chuoi rong thanh gia tri thieu (NA)."""
    sach = cot.where(cot.isna(), cot.astype(str).str.strip())
    return sach.where(sach != "", pd.NA)


def _chuan_hoa_iso3(cot_iso: pd.Series) -> pd.Series:
    """Viet hoa ma ISO3; giu ma dung 3 chu cai ASCII, con lai doi thanh NA."""
    sach = _lam_sach_chuoi(cot_iso)
    ket_qua = [
        gia_tri.upper()
        if pd.notna(gia_tri)
        and len(gia_tri) == 3
        and gia_tri.isascii()
        and gia_tri.isalpha()
        else pd.NA
        for gia_tri in sach
    ]
    return pd.Series(ket_qua, index=cot_iso.index, dtype="object")


class BoLamSachWorldBank:
    """Lam sach, chuan hoa va phan tang quartile du lieu GDP PPP World Bank.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong BoLamSachWorldBank.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu tham so nhom GDP.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach World Bank voi cau hinh doc tu YAML.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh khong hop le hoac nhan quartile sai.
        """
        if isinstance(cau_hinh, QuanLyCauHinh):
            du_lieu = cau_hinh.du_lieu
            self._nam_dau = cau_hinh.nam_bat_dau
            self._nam_cuoi = cau_hinh.nam_ket_thuc
        elif isinstance(cau_hinh, dict):
            du_lieu = cau_hinh
            phan_tich_cfg = du_lieu.get("phan_tich", {})
            self._nam_dau = int(phan_tich_cfg.get("nam_bat_dau", 2000))
            self._nam_cuoi = int(phan_tich_cfg.get("nam_ket_thuc", 2025))
        else:
            raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh hoac dict.")

        if self._nam_dau > self._nam_cuoi:
            raise LoiDinhDangDuLieu(
                f"Khoang nam khong hop le: {self._nam_dau} > {self._nam_cuoi}."
            )

        wb_cfg = du_lieu.get("world_bank_api", {})
        if not isinstance(wb_cfg, dict):
            wb_cfg = {}

        self._chi_so = str(wb_cfg.get("chi_so", "NY.GDP.PCAP.PP.KD")).strip()
        cot_yaml = wb_cfg.get("cot_bat_buoc", COT_BAT_BUOC_MAC_DINH)
        self._cot_bat_buoc = [str(c) for c in cot_yaml]

        phan_tich = du_lieu.get("phan_tich", {})
        nhom_gdp = (
            phan_tich.get("nhom_gdp", {}) if isinstance(phan_tich, dict) else {}
        )
        if not isinstance(nhom_gdp, dict):
            nhom_gdp = {}

        self._phuong_phap_nhom = str(
            nhom_gdp.get("phuong_phap", "quartile")
        ).strip().lower()
        if self._phuong_phap_nhom != "quartile":
            raise LoiDinhDangDuLieu(
                f"Phuong phap phan tang '{self._phuong_phap_nhom}' chua duoc ho tro."
            )

        nhan_yaml = nhom_gdp.get("nhan", NHAN_NHOM_GDP_MAC_DINH)
        if not isinstance(nhan_yaml, list) or len(nhan_yaml) != 4:
            raise LoiDinhDangDuLieu(
                "Muc 'phan_tich.nhom_gdp.nhan' phai la danh sach dung 4 nhan."
            )
        self._nhan_nhom_gdp = [str(nhan).strip() for nhan in nhan_yaml]

        duong_dan_cfg = du_lieu.get("duong_dan", {})
        thu_muc_interim = (
            duong_dan_cfg.get("interim", "data/interim")
            if isinstance(duong_dan_cfg, dict)
            else "data/interim"
        )
        self._thu_muc_interim = Path(str(thu_muc_interim))
        self._thong_ke_chi_tiet: dict[str, int] = {}

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = "cau_hinh.yaml",
    ) -> BoLamSachWorldBank:
        """Tao BoLamSachWorldBank tu duong dan tep cau_hinh.yaml.

        Tham so:
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong BoLamSachWorldBank.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
            LoiDinhDangDuLieu: Khi tham so nhom GDP khong hop le.
        """
        return cls(QuanLyCauHinh(duong_dan))

    @property
    def thong_ke_chi_tiet(self) -> dict[str, int]:
        """Tra ve ban sao thong ke chi tiet cua lan xu ly gan nhat.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien ghi so dong xu ly o tung buoc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._thong_ke_chi_tiet)

    @property
    def nhan_nhom_gdp(self) -> list[str]:
        """Tra ve ban sao danh sach 4 nhan phan tang GDP quartile.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach 4 ten nhom GDP tu thap den cao.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._nhan_nhom_gdp)

    def thong_ke(self) -> dict[str, int]:
        """Tra ve thong ke 4 nhom khuyet tat chuan theo yeu cau do an.

        Tham so:
            Khong co tham so.

        Tra ve:
            Dict gom 4 khoa: gia_tri_thieu, ban_ghi_trung, kieu_sai, danh_muc_chuan_hoa.

        Ngoai le:
            Khong phat ngoai le.
        """
        tk = self._thong_ke_chi_tiet
        return {
            "gia_tri_thieu": tk.get("gia_tri_thieu", 0),
            "ban_ghi_trung": tk.get("ban_ghi_trung", 0),
            "kieu_sai": tk.get("kieu_sai", 0),
            "danh_muc_chuan_hoa": tk.get("danh_muc_chuan_hoa", 0),
        }

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon BoLamSachWorldBank.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi khoang nam loc va chi so GDP dang cau hinh.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"BoLamSachWorldBank(chi_so='{self._chi_so}', "
            f"nam_bat_dau={self._nam_dau}, nam_ket_thuc={self._nam_cuoi})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BoLamSachWorldBank theo chi so, khoang nam va nhan nhom.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung cau hinh loc/phan tang.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._chi_so == doi_tuong_khac._chi_so
            and self._nam_dau == doi_tuong_khac._nam_dau
            and self._nam_cuoi == doi_tuong_khac._nam_cuoi
            and self._nhan_nhom_gdp == doi_tuong_khac._nhan_nhom_gdp
        )

    @staticmethod
    def _dem_ngoai_lai_iqr(cot_gdp: pd.Series) -> int:
        """Dem so gia tri GDP nam ngoai khoang [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
        if len(cot_gdp) < 4:
            return 0
        q1 = float(cot_gdp.quantile(0.25))
        q3 = float(cot_gdp.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            return 0
        nguong_duoi = q1 - 1.5 * iqr
        nguong_tren = q3 + 1.5 * iqr
        return int(((cot_gdp < nguong_duoi) | (cot_gdp > nguong_tren)).sum())

    def chuan_hoa_du_lieu(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Chuan hoa cot, ISO3, kieu du lieu, khu trung va loc giai doan 2000-2025.

        Tham so:
            df: Bang du lieu World Bank tho doc tu bo nap API/bo dem.
            gioi_han_nam: Neu True se gioi han nam trong [nam_bat_dau, nam_ket_thuc].

        Tra ve:
            Bang du lieu sach gom 4 cot: country, iso3, year, gdp_per_capita_ppp_2021.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac khong con ban ghi sau loc.
            LoiThieuCot: Khi thieu mot hoac nhieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot date hoac value toan gia tri thieu/sai kieu.
        """
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu World Bank dau vao bi rong.")

        cot_thieu = [c for c in self._cot_bat_buoc if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang World Bank thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        tk: dict[str, int] = {"so_dong_vao": int(len(df))}

        iso_goc_chuoi = _lam_sach_chuoi(df["countryiso3code"])
        iso_chuan = _chuan_hoa_iso3(df["countryiso3code"])
        ten_chuan = _lam_sach_chuoi(df["country_name"])
        chi_so_chuan = _lam_sach_chuoi(df["indicator_id"])

        iso_doi = (
            df["countryiso3code"].notna()
            & iso_chuan.notna()
            & (df["countryiso3code"].astype(str) != iso_chuan)
        )
        ten_doi = (
            df["country_name"].notna()
            & ten_chuan.notna()
            & (df["country_name"].astype(str) != ten_chuan)
        )
        tk["danh_muc_chuan_hoa"] = int((iso_doi | ten_doi).sum())

        nam_goc = _lam_sach_chuoi(df["date"])
        year_so = pd.to_numeric(nam_goc, errors="coerce")
        year_so[year_so.notna() & (year_so % 1 != 0)] = pd.NA

        gdp_goc = _lam_sach_chuoi(df["value"])
        gdp_so = pd.to_numeric(gdp_goc, errors="coerce")

        iso_sai_dinh_dang = iso_goc_chuoi.notna() & iso_chuan.isna()
        nam_sai_kieu = nam_goc.notna() & year_so.isna()
        gdp_sai_kieu = gdp_goc.notna() & gdp_so.isna()
        tk["kieu_sai"] = int(
            iso_sai_dinh_dang.sum() + nam_sai_kieu.sum() + gdp_sai_kieu.sum()
        )

        if year_so.isna().all():
            raise LoiDinhDangDuLieu("Cot 'date' khong co gia tri nam hop le nao.")
        if gdp_so.isna().all():
            raise LoiDinhDangDuLieu(
                "Cot 'value' toan gia tri thieu hoac sai kieu so."
            )

        bang = pd.DataFrame(
            {
                "country": ten_chuan,
                "iso3": iso_chuan,
                "indicator_id": chi_so_chuan,
                "year": year_so,
                "gdp_per_capita_ppp_2021": gdp_so,
            }
        )

        # Loc dung chi so GDP PPP neu bang co lan chi so khac
        dung_chi_so = bang["indicator_id"] == self._chi_so
        tk["so_dong_sai_chi_so_loai"] = int((~dung_chi_so).sum())
        bang = bang[dung_chi_so].copy()

        # Thong ke chi tiet thieu ISO3 va thieu GDP truoc khi loai
        tk["so_dong_iso3_thieu_hoac_sai"] = int(bang["iso3"].isna().sum())
        tk["so_dong_gdp_thieu"] = int(bang["gdp_per_capita_ppp_2021"].isna().sum())

        cot_kiem = [
            "country",
            "iso3",
            "indicator_id",
            "year",
            "gdp_per_capita_ppp_2021",
        ]
        thieu = bang[cot_kiem].isna().any(axis=1)
        tk["gia_tri_thieu"] = int(thieu.sum())
        bang = bang[~thieu].copy()

        bang["year"] = bang["year"].astype(int)
        bang["gdp_per_capita_ppp_2021"] = bang["gdp_per_capita_ppp_2021"].astype(float)

        # Kiem tra GDP am hoac bang 0 (bat thuong khong hop le ve mat kinh te)
        la_gdp_am_hoac_khong = bang["gdp_per_capita_ppp_2021"] <= 0
        tk["so_dong_gdp_am_hoac_khong"] = int(la_gdp_am_hoac_khong.sum())
        if tk["so_dong_gdp_am_hoac_khong"] > 0:
            NHAT_KY.warning(
                "Loai %d dong GDP am hoac bang 0.",
                tk["so_dong_gdp_am_hoac_khong"],
            )
        bang = bang[~la_gdp_am_hoac_khong].copy()

        # Kiem tra trung lap theo khoa (iso3, indicator_id, year)
        trung = bang.duplicated(
            subset=["iso3", "indicator_id", "year"], keep="first"
        )
        tk["ban_ghi_trung"] = int(trung.sum())
        if tk["ban_ghi_trung"] > 0:
            NHAT_KY.warning(
                "Loai %d ban ghi trung khoa (iso3, indicator_id, year).",
                tk["ban_ghi_trung"],
            )
        bang = bang[~trung].copy()

        # Gioi han trong giai doan nam cau hinh (2000-2025)
        if gioi_han_nam:
            trong_nam = (bang["year"] >= self._nam_dau) & (
                bang["year"] <= self._nam_cuoi
            )
            tk["so_dong_ngoai_khoang_nam"] = int((~trong_nam).sum())
            bang = bang[trong_nam].copy()
        else:
            tk["so_dong_ngoai_khoang_nam"] = 0

        if bang.empty:
            raise LoiDuLieuRong(
                "Khong con ban ghi World Bank hop le nao sau khi lam sach."
            )

        # Thong ke ngoai lai IQR (chi ghi nhan, khong xoa cac nuoc GDP cao thuc te)
        tk["so_dong_gdp_ngoai_lai_iqr"] = self._dem_ngoai_lai_iqr(
            bang["gdp_per_capita_ppp_2021"]
        )
        tk["so_dong_ra"] = int(len(bang))
        self._thong_ke_chi_tiet = tk

        NHAT_KY.info(
            "Chuan hoa World Bank xong: vao=%d, ra=%d, thieu=%d, trung=%d, "
            "gdp_am_khong=%d, ngoai_lai_iqr=%d.",
            tk["so_dong_vao"],
            tk["so_dong_ra"],
            tk["gia_tri_thieu"],
            tk["ban_ghi_trung"],
            tk["so_dong_gdp_am_hoac_khong"],
            tk["so_dong_gdp_ngoai_lai_iqr"],
        )

        ket_qua = (
            bang[COT_CHUAN_TRUOC_PHAN_TANG]
            .sort_values(["year", "iso3"])
            .reset_index(drop=True)
        )
        return ket_qua

    def _gan_nhom_mot_nam(self, cot_gdp: pd.Series, nam: int) -> pd.Series:
        """Phan tang quartile cho mot nam cu the, xu ly an toan khi trung hoac it dong."""
        so_dong = len(cot_gdp)
        if so_dong < 4:
            NHAT_KY.warning(
                "Nam %d chi co %d quoc gia (< 4), dung phan vi xep hang de gan nhom.",
                nam,
                so_dong,
            )
            phan_vi = cot_gdp.rank(method="first", pct=True)
            nhom = pd.cut(
                phan_vi,
                bins=[0.0, 0.25, 0.5, 0.75, 1.0],
                labels=self._nhan_nhom_gdp,
                include_lowest=True,
            )
            return nhom.astype(str)

        try:
            nhom = pd.qcut(cot_gdp, q=4, labels=self._nhan_nhom_gdp)
        except ValueError:
            xep_hang = cot_gdp.rank(method="first")
            nhom = pd.qcut(xep_hang, q=4, labels=self._nhan_nhom_gdp)
        return nhom.astype(str)

    def phan_tang_gdp_theo_nam(self, df_chuan: pd.DataFrame) -> pd.DataFrame:
        """Phan nhom quoc gia theo GDP PPP bang phuong phap quartile rieng tung nam.

        Tham so:
            df_chuan: Bang World Bank da chuan hoa (co 4 cot chuan truoc phan tang).

        Tra ve:
            Bang moi gom du 5 cot chuan: country, iso3, year,
            gdp_per_capita_ppp_2021, gdp_tier.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao bi rong.
            LoiThieuCot: Khi bang thieu cot can thiet de phan tang.
        """
        if df_chuan.empty:
            raise LoiDuLieuRong("Bang du lieu World Bank rong, khong the phan tang.")

        cot_thieu = [
            c for c in COT_CHUAN_TRUOC_PHAN_TANG if c not in df_chuan.columns
        ]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang thieu cot de phan tang GDP: {', '.join(cot_thieu)}."
            )

        # Sap xep co dinh theo (year, gdp, iso3) de ket qua rank/qcut luon tai lap
        bang = (
            df_chuan[COT_CHUAN_TRUOC_PHAN_TANG]
            .copy()
            .sort_values(["year", "gdp_per_capita_ppp_2021", "iso3"])
            .reset_index(drop=True)
        )

        cac_nhom_nam: list[pd.Series] = []
        for nam, nhom_df in bang.groupby("year", sort=True):
            cac_nhom_nam.append(
                self._gan_nhom_mot_nam(
                    cot_gdp=nhom_df["gdp_per_capita_ppp_2021"],
                    nam=int(nam),
                )
            )

        bang["gdp_tier"] = pd.concat(cac_nhom_nam).reindex(bang.index)
        ket_qua = (
            bang[COT_DAU_RA_CHUAN]
            .sort_values(["year", "iso3"])
            .reset_index(drop=True)
        )
        return ket_qua

    def lam_sach(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Lam sach va phan tang quartile GDP World Bank (khong sua df, khong ghi tep).

        Tham so:
            df: Bang du lieu World Bank tho doc tu API hoac bo dem.
            gioi_han_nam: Neu True se gioi han nam trong [nam_bat_dau, nam_ket_thuc].

        Tra ve:
            Bang sach voi 5 cot: country, iso3, year,
            gdp_per_capita_ppp_2021, gdp_tier.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac het du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot date hoac value toan gia tri thieu/sai kieu.
        """
        df_chuan = self.chuan_hoa_du_lieu(df=df, gioi_han_nam=gioi_han_nam)
        ket_qua = self.phan_tang_gdp_theo_nam(df_chuan=df_chuan)
        self._thong_ke_chi_tiet["so_nam_phan_tang"] = int(ket_qua["year"].nunique())

        NHAT_KY.info(
            "Lam sach va phan tang World Bank xong: %d dong, %d nam (%d-%d).",
            len(ket_qua),
            self._thong_ke_chi_tiet["so_nam_phan_tang"],
            int(ket_qua["year"].min()),
            int(ket_qua["year"].max()),
        )
        return ket_qua

    def luu_du_lieu(
        self,
        df_sach: pd.DataFrame,
        duong_dan_ra: str | Path | None = None,
    ) -> Path:
        """Luu bang World Bank sach va da phan tang ra CSV trong data/interim/.

        Tham so:
            df_sach: Bang du lieu World Bank da lam sach va phan tang.
            duong_dan_ra: Duong dan tep dich; neu None se luu world_bank_clean.csv.

        Tra ve:
            Doi tuong Path tro toi tep CSV vua luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu can luu bi rong.
            LoiThieuCot: Khi bang thieu cot chuan dau ra.
        """
        if df_sach.empty:
            raise LoiDuLieuRong("Khong the luu bang World Bank sach bi rong.")
        cot_thieu = [c for c in COT_DAU_RA_CHUAN if c not in df_sach.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang dau ra thieu cac cot chuan: {', '.join(cot_thieu)}."
            )

        dich = (
            self._thu_muc_interim / "world_bank_clean.csv"
            if duong_dan_ra is None
            else Path(duong_dan_ra)
        )
        dich.parent.mkdir(parents=True, exist_ok=True)
        df_sach.to_csv(dich, index=False, encoding="utf-8")
        NHAT_KY.info(
            "Da luu du lieu World Bank sach tai '%s' (%d dong).",
            dich,
            len(df_sach),
        )
        return dich


def lam_sach_world_bank(
    df: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Ham vo mong lam sach va phan tang du lieu GDP World Bank theo cau hinh YAML.

    Tham so:
        df: Bang du lieu World Bank tho.
        cau_hinh: Doi tuong QuanLyCauHinh hoac dict; neu None se doc cau_hinh.yaml.

    Tra ve:
        Bang du lieu World Bank sach gom 5 cot chuan (bao gom gdp_tier).

    Ngoai le:
        LoiDuLieuRong: Khi bang rong hoac khong con du lieu sau loc.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_lam_sach = (
        BoLamSachWorldBank.tu_tep_cau_hinh()
        if cau_hinh is None
        else BoLamSachWorldBank(cau_hinh)
    )
    return bo_lam_sach.lam_sach(df)
