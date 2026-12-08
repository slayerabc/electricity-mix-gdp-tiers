"""Lam sach va chuan hoa du lieu Ember Yearly theo cau hinh YAML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot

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
