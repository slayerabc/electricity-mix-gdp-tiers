from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot
from .nap import BoNapEmberCsv

NHAT_KY = logging.getLogger(__name__)

COT_DAU_RA_CHUAN_EMBER_NAM = ["country", "iso3", "year", "source", "generation_twh"]
COT_BAT_BUOC_MAC_DINH_EMBER_NAM = [
    "Area",
    "ISO 3 code",
    "Year",
    "Area type",
    "Electricity source",
    "Is aggregated source",
    "Generation (TWh)",
]
# Nguon cha -> cac nguon con tuong ung trong Ember de tranh cong trung 2 lan
NGUON_TONG_HOP_TRUNG: dict[str, tuple[str, ...]] = {
    "wind": ("onshore wind", "offshore wind"),
    "coal": ("lignite", "hard coal"),
    "fossil": ("lignite", "hard coal", "coal", "gas", "other fossil"),
}

COT_CHUAN_TRUOC_PHAN_TANG = [
    "country",
    "iso3",
    "year",
    "gdp_per_capita_ppp_2021",
]
COT_DAU_RA_CHUAN_WB = [
    "country",
    "iso3",
    "year",
    "gdp_per_capita_ppp_2021",
    "gdp_tier",
]
COT_BAT_BUOC_MAC_DINH_WB = [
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

#-------------------------------------------------------------------
"""Lam sach va chuan hoa du lieu Ember Yearly theo cau hinh YAML."""


def _lam_sach_chuoi(cot: pd.Series) -> pd.Series:
    """Cat khoang trang hai dau va doi chuoi rong thanh thieu (NA)."""
    sach = cot.where(cot.isna(), cot.astype(str).str.strip())
    return sach.where(sach != "", pd.NA)


def _chuan_hoa_iso3(cot_iso: pd.Series) -> pd.Series:
    """Viet hoa ma ISO3; giu ma dung 3 chu cai ASCII, con lai thanh NA."""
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


class BoLamSachEmberNam:
    """Lam sach, chuan hoa va doi chieu du lieu Ember Yearly theo cau hinh YAML.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong BoLamSachEmberNam.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh khong hop le hoac thieu bang nguon.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach bang cach nhan cau hinh tu ben ngoai.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu chuan_hoa_nguon.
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

        phan_tich = du_lieu.get("phan_tich", {})
        bang_nguon = (
            phan_tich.get("chuan_hoa_nguon") if isinstance(phan_tich, dict) else None
        )
        if not isinstance(bang_nguon, dict) or not bang_nguon:
            raise LoiDinhDangDuLieu(
                "Thieu muc 'phan_tich.chuan_hoa_nguon' trong cau hinh."
            )

        self._chuan_hoa_nguon = {
            str(k).strip().lower(): str(v).strip() for k, v in bang_nguon.items()
        }
        cot_yaml = du_lieu.get("cot", {}).get("ember_nam_goc", COT_BAT_BUOC_MAC_DINH_EMBER_NAM)
        self._cot_bat_buoc = [str(c) for c in cot_yaml]
        self._area_type_giu = str(
            du_lieu.get("doc_du_lieu", {}).get(
                "ember_area_type_giu", "Country or economy"
            )
        )
        self._thu_muc_interim = Path(
            du_lieu.get("duong_dan", {}).get("interim", "data/interim")
        )
        self._thong_ke_chi_tiet: dict[str, int] = {}
        self._bang_doi_chieu_gan_nhat = pd.DataFrame()

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = "cau_hinh.yaml",
    ) -> BoLamSachEmberNam:
        """Tao BoLamSachEmberNam tu duong dan tep cau_hinh.yaml.

        Tham so:
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong BoLamSachEmberNam.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
        """
        return cls(QuanLyCauHinh(duong_dan))

    @property
    def thong_ke_chi_tiet(self) -> dict[str, int]:
        """Tra ve ban sao thong ke chi tiet cua lan lam sach gan nhat.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien ghi so dong xu ly o tung buoc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._thong_ke_chi_tiet)

    @property
    def bang_doi_chieu_gan_nhat(self) -> pd.DataFrame:
        """Tra ve bang doi chieu Total generation voi tong cac nguon thanh phan.

        Tham so:
            Khong co tham so.

        Tra ve:
            Ban sao DataFrame doi chieu theo tung cap (iso3, year).

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._bang_doi_chieu_gan_nhat.copy()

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
        """Tra ve chuoi mo ta ngan gon BoLamSachEmberNam.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi khoang nam loc cua bo lam sach.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"BoLamSachEmberNam(nam_bat_dau={self._nam_dau}, "
            f"nam_ket_thuc={self._nam_cuoi})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BoLamSachEmberNam theo khoang nam va bang nguon.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung cau hinh loc/chuan hoa.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._nam_dau == doi_tuong_khac._nam_dau
            and self._nam_cuoi == doi_tuong_khac._nam_cuoi
            and self._chuan_hoa_nguon == doi_tuong_khac._chuan_hoa_nguon
        )

    def _chuan_hoa_bang_va_loc(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Kiem tra cot, ep kieu, loc cap quoc gia, bo thieu va loc khoang nam."""
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu Ember Yearly dau vao bi rong.")

        cot_thieu = [c for c in self._cot_bat_buoc if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang Ember Yearly thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        bang = pd.DataFrame(
            {
                "country": _lam_sach_chuoi(df["Area"]),
                "iso3": _chuan_hoa_iso3(df["ISO 3 code"]),
                "area_type": _lam_sach_chuoi(df["Area type"]),
                "source_goc": _lam_sach_chuoi(df["Electricity source"]),
            }
        )
        year_so = pd.to_numeric(df["Year"], errors="coerce")
        year_so[year_so.notna() & (year_so % 1 != 0)] = pd.NA
        gen_so = pd.to_numeric(df["Generation (TWh)"], errors="coerce")

        tk["kieu_sai"] = int((df["Year"].notna() & year_so.isna()).sum()) + int(
            (df["Generation (TWh)"].notna() & gen_so.isna()).sum()
        )
        if year_so.isna().all():
            raise LoiDinhDangDuLieu("Cot 'Year' khong co gia tri nam hop le nao.")
        if gen_so.isna().all():
            raise LoiDinhDangDuLieu(
                "Cot 'Generation (TWh)' toan gia tri thieu hoac sai kieu."
            )
        bang["year"] = year_so
        bang["generation_twh"] = gen_so

        # Giu dung dong cap quoc gia, loai dong khu vuc (nhu EU)
        la_quoc_gia = bang["area_type"] == self._area_type_giu
        tk["so_dong_khu_vuc_loai"] = int((~la_quoc_gia).sum())
        bang = bang[la_quoc_gia].copy()

        # Loai dong thieu bat ky cot bat buoc nao
        cot_kiem = ["country", "iso3", "year", "source_goc", "generation_twh"]
        thieu = bang[cot_kiem].isna().any(axis=1)
        tk["gia_tri_thieu"] = int(thieu.sum())
        bang = bang[~thieu].copy()
        bang["year"] = bang["year"].astype(int)

        if gioi_han_nam:
            trong_nam = (bang["year"] >= self._nam_dau) & (
                bang["year"] <= self._nam_cuoi
            )
            tk["so_dong_ngoai_khoang_nam"] = int((~trong_nam).sum())
            bang = bang[trong_nam].copy()
        else:
            tk["so_dong_ngoai_khoang_nam"] = 0
        return bang

    def _xu_ly_nguon_va_gop(
        self,
        bang: pd.DataFrame,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Loai trung, chuan hoa ten nguon theo YAML, xu ly so am va cong gop."""
        bang = bang.copy()
        bang["source_lower"] = bang["source_goc"].str.lower()

        # 1. Loai ban ghi trung khoa goc (iso3, year, source_lower)
        trung = bang.duplicated(subset=["iso3", "year", "source_lower"], keep="first")
        tk["ban_ghi_trung"] = int(trung.sum())
        bang = bang[~trung].copy()

        # 2. Chi giu nguon co trong bang chuan_hoa_nguon cua cau_hinh.yaml
        trong_yaml = bang["source_lower"].isin(self._chuan_hoa_nguon)
        tk["so_dong_nguon_tong_hop_bo"] = int((~trong_yaml).sum())
        bang = bang[trong_yaml].copy()

        # 3. Bo nguon cha (wind, coal, fossil) neu (iso3, year) da co nguon con
        giu_dong = [True] * len(bang)
        cac_cap = list(zip(bang["iso3"], bang["year"]))
        for cha, tap_con in NGUON_TONG_HOP_TRUNG.items():
            con = bang[bang["source_lower"].isin(tap_con)]
            if con.empty:
                continue
            cap_co_con = set(zip(con["iso3"], con["year"]))
            for i, (nguon, cap) in enumerate(zip(bang["source_lower"], cac_cap)):
                if nguon == cha and cap in cap_co_con:
                    giu_dong[i] = False
        tk["so_dong_nguon_tong_hop_bo"] += giu_dong.count(False)
        bang = bang[giu_dong].copy()

        # 4. Doi ten nguon theo YAML va xu ly gia tri am
        bang["source"] = bang["source_lower"].map(self._chuan_hoa_nguon)
        tk["danh_muc_chuan_hoa"] = int((bang["source"] != bang["source_goc"]).sum())

        la_net_imports = bang["source"] == "net_imports"
        la_am = bang["generation_twh"] < 0
        tk["so_dong_net_imports_am_giu"] = int((la_am & la_net_imports).sum())
        am_bat_thuong = la_am & (~la_net_imports)
        tk["so_dong_phat_am_loai"] = int(am_bat_thuong.sum())
        if tk["so_dong_phat_am_loai"] > 0:
            NHAT_KY.warning(
                "Loai %d dong san luong am bat thuong (khong phai net_imports).",
                tk["so_dong_phat_am_loai"],
            )
        bang = bang[~am_bat_thuong].copy()

        # 5. Cong gop cac nguon con cung ten chuan (vd Onshore + Offshore -> wind)
        ket_qua = (
            bang.groupby(["country", "iso3", "year", "source"], as_index=False)[
                "generation_twh"
            ]
            .sum()
            .sort_values(["iso3", "year", "source"])
            .reset_index(drop=True)
        )
        ket_qua["generation_twh"] = ket_qua["generation_twh"].round(6)
        return ket_qua[COT_DAU_RA_CHUAN_EMBER_NAM]

    def kiem_tra_nhat_quan(
        self,
        df_tho: pd.DataFrame,
        df_sach: pd.DataFrame,
        nguong_lech_twh: float = 0.05,
    ) -> pd.DataFrame:
        """Doi chieu Total generation goc voi tong cac nguon phat thanh phan.

        Tham so:
            df_tho: Bang du lieu Ember Yearly tho (co dong Total generation).
            df_sach: Bang du lieu da lam sach gom cac nguon thanh phan.
            nguong_lech_twh: Nguong sai so lam tron cho phep (TWh).

        Tra ve:
            Bang DataFrame doi chieu theo tung cap (iso3, year).

        Ngoai le:
            Khong phat ngoai le neu khong co dong Total generation de doi chieu.
        """
        cot_ket_qua = [
            "iso3",
            "year",
            "total_generation_twh",
            "tong_thanh_phan_twh",
            "chenh_lech_twh",
            "khop",
        ]
        cot_can = {"ISO 3 code", "Year", "Area type", "Electricity source", "Generation (TWh)"}
        if not cot_can.issubset(df_tho.columns) or df_sach.empty:
            return pd.DataFrame(columns=cot_ket_qua)

        nguon_tho = _lam_sach_chuoi(df_tho["Electricity source"]).str.lower()
        khu_vuc_tho = _lam_sach_chuoi(df_tho["Area type"])
        la_tong = (khu_vuc_tho == self._area_type_giu) & (nguon_tho == "total generation")

        bang_tong = pd.DataFrame(
            {
                "iso3": _chuan_hoa_iso3(df_tho.loc[la_tong, "ISO 3 code"]),
                "year": pd.to_numeric(df_tho.loc[la_tong, "Year"], errors="coerce"),
                "total_generation_twh": pd.to_numeric(
                    df_tho.loc[la_tong, "Generation (TWh)"], errors="coerce"
                ),
            }
        ).dropna()
        if bang_tong.empty:
            return pd.DataFrame(columns=cot_ket_qua)

        bang_tong["year"] = bang_tong["year"].astype(int)
        bang_tong = bang_tong.drop_duplicates(subset=["iso3", "year"])

        # Khong tinh net_imports vao tong san luong phat dien noi dia
        thanh_phan = df_sach[df_sach["source"] != "net_imports"]
        tong_tp = (
            thanh_phan.groupby(["iso3", "year"], as_index=False)["generation_twh"]
            .sum()
            .rename(columns={"generation_twh": "tong_thanh_phan_twh"})
        )

        doi_chieu = bang_tong.merge(tong_tp, on=["iso3", "year"], how="inner")
        doi_chieu["chenh_lech_twh"] = (
            doi_chieu["total_generation_twh"] - doi_chieu["tong_thanh_phan_twh"]
        ).abs().round(6)
        doi_chieu["khop"] = doi_chieu["chenh_lech_twh"] <= nguong_lech_twh
        return doi_chieu.sort_values(["iso3", "year"]).reset_index(drop=True)

    def lam_sach(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Lam sach bang du lieu Ember Yearly va tra ve DataFrame moi (khong ghi tep).

        Tham so:
            df: Bang du lieu Ember Yearly tho doc tu CSV.
            gioi_han_nam: Neu True se loc trong khoang nam cau hinh (2000-2025).

        Tra ve:
            Bang sach voi 5 cot: country, iso3, year, source, generation_twh.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac het du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot Year hoac Generation (TWh) toan gia tri sai.
        """
        tk: dict[str, int] = {"so_dong_vao": int(len(df))}
        bang = self._chuan_hoa_bang_va_loc(df, gioi_han_nam, tk)
        ket_qua = self._xu_ly_nguon_va_gop(bang, tk)
        if ket_qua.empty:
            raise LoiDuLieuRong("Khong con ban ghi hop le nao sau khi lam sach.")

        doi_chieu = self.kiem_tra_nhat_quan(df, ket_qua)
        tk["so_cap_doi_chieu"] = int(len(doi_chieu))
        tk["so_cap_khong_khop"] = (
            int((~doi_chieu["khop"]).sum()) if not doi_chieu.empty else 0
        )
        tk["so_dong_ra"] = int(len(ket_qua))
        self._thong_ke_chi_tiet = tk
        self._bang_doi_chieu_gan_nhat = doi_chieu

        NHAT_KY.info(
            "Lam sach Ember Yearly xong: vao=%d, ra=%d, doi_chieu_khong_khop=%d/%d.",
            tk["so_dong_vao"],
            tk["so_dong_ra"],
            tk["so_cap_khong_khop"],
            tk["so_cap_doi_chieu"],
        )
        return ket_qua

    def luu_du_lieu(
        self,
        df_sach: pd.DataFrame,
        duong_dan_ra: str | Path | None = None,
    ) -> Path:
        """Luu bang Ember Yearly sach ra tep CSV trong data/interim/.

        Tham so:
            df_sach: Bang du lieu da lam sach.
            duong_dan_ra: Duong dan tep dich; neu None se luu ember_yearly_clean.csv.

        Tra ve:
            Doi tuong Path tro toi tep CSV vua luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu can luu bi rong.
            LoiThieuCot: Khi bang thieu cot chuan dau ra.
        """
        if df_sach.empty:
            raise LoiDuLieuRong("Khong the luu bang Ember Yearly sach bi rong.")
        cot_thieu = [c for c in COT_DAU_RA_CHUAN_EMBER_NAM if c not in df_sach.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang dau ra thieu cac cot chuan: {', '.join(cot_thieu)}."
            )

        dich = (
            self._thu_muc_interim / "ember_yearly_clean.csv"
            if duong_dan_ra is None
            else Path(duong_dan_ra)
        )
        dich.parent.mkdir(parents=True, exist_ok=True)
        df_sach.to_csv(dich, index=False, encoding="utf-8")
        NHAT_KY.info("Da luu du lieu Ember Yearly sach tai '%s' (%d dong).", dich, len(df_sach))
        return dich


def lam_sach_ember_nam(
    df: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Ham vo mong lam sach du lieu Ember Yearly theo cau hinh YAML.

    Tham so:
        df: Bang du lieu Ember Yearly tho.
        cau_hinh: Doi tuong QuanLyCauHinh hoac dict; neu None se doc cau_hinh.yaml.

    Tra ve:
        Bang du lieu Ember Yearly da lam sach va chuan hoa.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong hoac khong con du lieu sau loc.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_lam_sach = (
        BoLamSachEmberNam.tu_tep_cau_hinh()
        if cau_hinh is None
        else BoLamSachEmberNam(cau_hinh)
    )
    return bo_lam_sach.lam_sach(df)

#-------------------------------------------------------------------
"""Lam sach va chuan hoa du lieu Ember Monthly theo cau hinh YAML."""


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

#-------------------------------------------------------------------
"""Lam sach, chuan hoa va phan tang du lieu GDP PPP World Bank theo cau hinh YAML."""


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
        cot_yaml = wb_cfg.get("cot_bat_buoc", COT_BAT_BUOC_MAC_DINH_WB)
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

    def _chuan_hoa_cot_va_kieu(
        self,
        df: pd.DataFrame,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Kiem tra cot, cat khoang trang, chuan hoa ISO3 va ep kieu nam/GDP."""
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu World Bank dau vao bi rong.")

        cot_thieu = [c for c in self._cot_bat_buoc if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang World Bank thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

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

        iso_sai = iso_goc_chuoi.notna() & iso_chuan.isna()
        nam_sai = nam_goc.notna() & year_so.isna()
        gdp_sai = gdp_goc.notna() & gdp_so.isna()
        tk["kieu_sai"] = int(iso_sai.sum() + nam_sai.sum() + gdp_sai.sum())

        if year_so.isna().all():
            raise LoiDinhDangDuLieu("Cot 'date' khong co gia tri nam hop le nao.")
        if gdp_so.isna().all():
            raise LoiDinhDangDuLieu(
                "Cot 'value' toan gia tri thieu hoac sai kieu so."
            )

        return pd.DataFrame(
            {
                "country": ten_chuan,
                "iso3": iso_chuan,
                "indicator_id": chi_so_chuan,
                "year": year_so,
                "gdp_per_capita_ppp_2021": gdp_so,
            }
        )

    def _loc_va_khu_trung(
        self,
        bang: pd.DataFrame,
        gioi_han_nam: bool,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Loc chi so, bo dong thieu/GDP <= 0, khu trung khoa va loc khoang nam."""
        dung_chi_so = bang["indicator_id"] == self._chi_so
        tk["so_dong_sai_chi_so_loai"] = int((~dung_chi_so).sum())
        bang = bang[dung_chi_so].copy()

        tk["so_dong_iso3_thieu_hoac_sai"] = int(bang["iso3"].isna().sum())
        tk["so_dong_gdp_thieu"] = int(bang["gdp_per_capita_ppp_2021"].isna().sum())

        thieu = bang.isna().any(axis=1)
        tk["gia_tri_thieu"] = int(thieu.sum())
        bang = bang[~thieu].copy()

        bang["year"] = bang["year"].astype(int)
        bang["gdp_per_capita_ppp_2021"] = bang["gdp_per_capita_ppp_2021"].astype(float)

        la_gdp_am_khong = bang["gdp_per_capita_ppp_2021"] <= 0
        tk["so_dong_gdp_am_hoac_khong"] = int(la_gdp_am_khong.sum())
        if tk["so_dong_gdp_am_hoac_khong"] > 0:
            NHAT_KY.warning(
                "Loai %d dong GDP am hoac bang 0.",
                tk["so_dong_gdp_am_hoac_khong"],
            )
        bang = bang[~la_gdp_am_khong].copy()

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

        if gioi_han_nam:
            trong_nam = (bang["year"] >= self._nam_dau) & (
                bang["year"] <= self._nam_cuoi
            )
            tk["so_dong_ngoai_khoang_nam"] = int((~trong_nam).sum())
            bang = bang[trong_nam].copy()
        else:
            tk["so_dong_ngoai_khoang_nam"] = 0
        return bang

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
        tk: dict[str, int] = {"so_dong_vao": int(len(df))}
        bang = self._chuan_hoa_cot_va_kieu(df=df, tk=tk)
        bang = self._loc_va_khu_trung(bang=bang, gioi_han_nam=gioi_han_nam, tk=tk)

        if bang.empty:
            raise LoiDuLieuRong(
                "Khong con ban ghi World Bank hop le nao sau khi lam sach."
            )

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

        return (
            bang[COT_CHUAN_TRUOC_PHAN_TANG]
            .sort_values(["year", "iso3"])
            .reset_index(drop=True)
        )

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
            bang[COT_DAU_RA_CHUAN_WB]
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
        cot_thieu = [c for c in COT_DAU_RA_CHUAN_WB if c not in df_sach.columns]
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