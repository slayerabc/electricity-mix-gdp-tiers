"""Phan tich xu huong co cau nguon phat dien theo nam (2000-2025)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot
from .phan_tich import chia_phan_tram, tai_cau_hinh, tinh_tong

NHAT_KY = logging.getLogger(__name__)
DUONG_DAN_CAU_HINH_MAC_DINH = Path("cau_hinh.yaml")

COT_BAT_BUOC_PHAN_TICH_NAM = [
    "country",
    "iso3",
    "Total Generation",
    "Renewable Generation",
    "Fossil Generation",
    "Renewable Share",
    "Fossil Share",
    "Hydro Share",
    "Wind Share",
    "Solar Share",
]


class PhanTichXuHuongNam:
    """Phan tich xu huong co cau nguon dien theo nam tu ket qua Ember Yearly.

    Tham so:
        df_nam: Bang du lieu theo nam da tinh san luong va ty trong o Giai doan 2.
        cau_hinh: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong PhanTichXuHuongNam.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong hoac khong con dong trong khoang nam.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi trung khoa (iso3, Year) hoac sai cau hinh.
    """

    def __init__(
        self,
        df_nam: pd.DataFrame,
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo phan tich xu huong theo nam va chuan hoa du lieu dau vao.

        Tham so:
            df_nam: Bang du lieu Ember Yearly da tinh ty trong tu Giai doan 2.
            cau_hinh: Doi tuong QuanLyCauHinh, dict, duong dan YAML hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu rong hoac het dong sau khi loc nam.
            LoiThieuCot: Khi thieu cot bat buoc hoac thieu cot nam.
            LoiDinhDangDuLieu: Khi cot nam sai kieu, trung khoa hoac sai cau hinh.
        """
        self._cau_hinh = self._doc_cau_hinh(cau_hinh)
        self._nam_bat_dau, self._nam_ket_thuc = self._lay_khoang_nam(self._cau_hinh)
        self._thu_muc_ket_qua = self._lay_thu_muc_ket_qua(self._cau_hinh)
        self._du_lieu = self._chuan_bi_du_lieu(df_nam)

    @staticmethod
    def _doc_cau_hinh(
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None,
    ) -> dict[str, Any]:
        """Doc tu dien cau hinh tu QuanLyCauHinh, dict hoac duong dan YAML."""
        if isinstance(cau_hinh, QuanLyCauHinh):
            return cau_hinh.du_lieu
        if isinstance(cau_hinh, dict):
            return cau_hinh
        if cau_hinh is None or isinstance(cau_hinh, (str, Path)):
            duong_dan = DUONG_DAN_CAU_HINH_MAC_DINH if cau_hinh is None else cau_hinh
            return tai_cau_hinh(duong_dan)
        raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh, dict, str hoac Path.")

    @staticmethod
    def _lay_khoang_nam(cau_hinh: dict[str, Any]) -> tuple[int, int]:
        """Lay nam_bat_dau va nam_ket_thuc tu phan_tich trong cau hinh."""
        phan_tich = cau_hinh.get("phan_tich")
        if not isinstance(phan_tich, dict):
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich' trong cau hinh.")
        if "nam_bat_dau" not in phan_tich or "nam_ket_thuc" not in phan_tich:
            raise LoiDinhDangDuLieu(
                "Thieu 'nam_bat_dau' hoac 'nam_ket_thuc' trong 'phan_tich'."
            )
        nam_dau = phan_tich["nam_bat_dau"]
        nam_cuoi = phan_tich["nam_ket_thuc"]
        if isinstance(nam_dau, bool) or isinstance(nam_cuoi, bool):
            raise LoiDinhDangDuLieu("Khoang nam phai la so nguyen.")
        if not isinstance(nam_dau, int) or not isinstance(nam_cuoi, int):
            raise LoiDinhDangDuLieu("Khoang nam phai la so nguyen.")
        if nam_dau > nam_cuoi:
            raise LoiDinhDangDuLieu(f"Khoang nam khong hop le: {nam_dau} > {nam_cuoi}.")
        return nam_dau, nam_cuoi

    @staticmethod
    def _lay_thu_muc_ket_qua(cau_hinh: dict[str, Any]) -> Path:
        """Lay thu muc luu ket qua phan tich theo nam tu duong_dan.ket_qua."""
        duong_dan = cau_hinh.get("duong_dan", {})
        goc_kq = "ket_qua"
        if isinstance(duong_dan, dict) and duong_dan.get("ket_qua"):
            goc_kq = str(duong_dan["ket_qua"])
        return Path(goc_kq) / "phan_tich_nam"

    def _chuan_bi_du_lieu(self, df_nam: pd.DataFrame) -> pd.DataFrame:
        """Kiem tra cot, chuan hoa kieu so, loc khoang nam va kiem tra trung khoa."""
        if df_nam is None or df_nam.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao cho phan tich nam bi rong.")

        bang = df_nam.copy()
        if "Year" not in bang.columns:
            if "year" in bang.columns:
                bang = bang.rename(columns={"year": "Year"})
            else:
                raise LoiThieuCot("Thieu cot nam ('Year' hoac 'year') trong du lieu.")

        cot_thieu = [c for c in COT_BAT_BUOC_PHAN_TICH_NAM if c not in bang.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang du lieu thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        bang["country"] = bang["country"].astype("string").str.strip()
        bang["iso3"] = bang["iso3"].astype("string").str.strip().str.upper()

        nam_so = pd.to_numeric(bang["Year"], errors="coerce")
        if nam_so.isna().any():
            raise LoiDinhDangDuLieu("Cot 'Year' chua gia tri nam khong hop le.")
        bang["Year"] = nam_so.astype(int)

        cot_so = [
            "Total Generation",
            "Renewable Generation",
            "Fossil Generation",
            "Renewable Share",
            "Fossil Share",
            "Hydro Share",
            "Wind Share",
            "Solar Share",
            "hydro",
            "wind",
            "solar",
            "nuclear",
            "bioenergy",
            "other_renewables",
        ]
        for cot in cot_so:
            if cot in bang.columns:
                bang[cot] = pd.to_numeric(bang[cot], errors="coerce")

        trong_khoang = (bang["Year"] >= self._nam_bat_dau) & (
            bang["Year"] <= self._nam_ket_thuc
        )
        bang = bang[trong_khoang].copy()
        if bang.empty:
            raise LoiDuLieuRong(
                f"Khong con dong nao trong khoang nam "
                f"{self._nam_bat_dau}-{self._nam_ket_thuc}."
            )

        if bang.duplicated(subset=["iso3", "Year"]).any():
            raise LoiDinhDangDuLieu(
                "Phat hien ban ghi trung khoa (iso3, Year) trong du lieu nam."
            )

        return bang.sort_values(["Year", "iso3"]).reset_index(drop=True)

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        df_nam: pd.DataFrame,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> PhanTichXuHuongNam:
        """Tao PhanTichXuHuongNam bang cach doc tep cau_hinh.yaml qua QuanLyCauHinh.

        Tham so:
            df_nam: Bang du lieu theo nam da tinh ty trong tu Giai doan 2.
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong PhanTichXuHuongNam.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap.
            LoiDuLieuRong: Khi bang du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
        """
        return cls(df_nam=df_nam, cau_hinh=QuanLyCauHinh(duong_dan))

    @property
    def du_lieu(self) -> pd.DataFrame:
        """Tra ve ban sao bang du lieu da loc theo khoang nam nghien cuu.

        Tham so:
            Khong co tham so.

        Tra ve:
            DataFrame chua du lieu cac quoc gia trong giai doan cau hinh.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._du_lieu.copy()

    @property
    def khoang_nam(self) -> tuple[int, int]:
        """Tra ve cap (nam_bat_dau, nam_ket_thuc) dang dung de phan tich.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tuple gom hai so nguyen (nam_bat_dau, nam_ket_thuc).

        Ngoai le:
            Khong phat ngoai le.
        """
        return (self._nam_bat_dau, self._nam_ket_thuc)

    def __len__(self) -> int:
        """Tra ve so dong (quoc gia - nam) trong bang phan tich.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen la tong so ban ghi.

        Ngoai le:
            Khong phat ngoai le.
        """
        return len(self._du_lieu)

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon doi tuong PhanTichXuHuongNam.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi so dong, so quoc gia va khoang nam phan tich.

        Ngoai le:
            Khong phat ngoai le.
        """
        so_nuoc = int(self._du_lieu["iso3"].nunique())
        return (
            f"PhanTichXuHuongNam(so_dong={len(self)}, so_quoc_gia={so_nuoc}, "
            f"nam={self._nam_bat_dau}-{self._nam_ket_thuc})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai PhanTichXuHuongNam theo khoang nam va noi dung bang.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop, cung khoang nam va cung du lieu.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self.khoang_nam == doi_tuong_khac.khoang_nam
            and self._du_lieu.equals(doi_tuong_khac._du_lieu)
        )

    def _lay_san_luong_nguon(self, df: pd.DataFrame, ten_nguon: str) -> pd.Series:
        """Lay san luong (TWh) cua mot nguon tu cot san luong hoac tinh tu ty trong."""
        if ten_nguon in df.columns:
            return pd.to_numeric(df[ten_nguon], errors="coerce")
        cot_share = f"{ten_nguon.capitalize()} Share"
        if cot_share in df.columns:
            return pd.to_numeric(df[cot_share], errors="coerce") * df["Total Generation"] / 100.0
        return pd.Series(0.0, index=df.index, dtype=float)

    def thong_ke_co_cau_theo_nam(self) -> pd.DataFrame:
        """Tong hop co cau nguon dien theo tung nam theo hai cach ro rang.

        Cach 1 (cap quoc gia): trung vi va trung binh ty trong cua tung nuoc.
        Cach 2 (khu vuc): tong san luong cua nguon chia tong san luong toan khu vuc.
        Dong thoi tinh ty trong 4 nguon chinh va phan con lai (hat nhan + sinh khoi).

        Tham so:
            Khong co tham so.

        Tra ve:
            DataFrame thong ke theo tung nam voi day du san luong va ty trong (%).

        Ngoai le:
            Khong phat ngoai le chu dong.
        """
        df = self._du_lieu.copy()
        df["_hydro_twh"] = self._lay_san_luong_nguon(df, "hydro")
        df["_wind_twh"] = self._lay_san_luong_nguon(df, "wind")
        df["_solar_twh"] = self._lay_san_luong_nguon(df, "solar")
        df["_nuclear_twh"] = self._lay_san_luong_nguon(df, "nuclear")
        df["_bioenergy_twh"] = self._lay_san_luong_nguon(df, "bioenergy")
        df["_other_re_twh"] = self._lay_san_luong_nguon(df, "other_renewables")
        df["_tai_tao_khac_twh"] = tinh_tong(df, ["_bioenergy_twh", "_other_re_twh"])

        nhom = df.groupby("Year", sort=True)
        bang = pd.DataFrame(
            {
                "Year": sorted(df["Year"].unique()),
                "so_quoc_gia": nhom["iso3"].nunique().to_numpy(),
                "tong_san_luong_twh": nhom["Total Generation"].sum(min_count=1).to_numpy(),
                "san_luong_tai_tao_twh": nhom["Renewable Generation"].sum(min_count=1).to_numpy(),
                "san_luong_hoa_thach_twh": nhom["Fossil Generation"].sum(min_count=1).to_numpy(),
                "san_luong_thuy_dien_twh": nhom["_hydro_twh"].sum(min_count=1).to_numpy(),
                "san_luong_gio_twh": nhom["_wind_twh"].sum(min_count=1).to_numpy(),
                "san_luong_mat_troi_twh": nhom["_solar_twh"].sum(min_count=1).to_numpy(),
                "san_luong_hat_nhan_twh": nhom["_nuclear_twh"].sum(min_count=1).to_numpy(),
                "san_luong_tai_tao_khac_twh": nhom["_tai_tao_khac_twh"].sum(min_count=1).to_numpy(),
                "trung_vi_tai_tao_quoc_gia_pct": nhom["Renewable Share"].median().to_numpy(),
                "trung_binh_tai_tao_quoc_gia_pct": nhom["Renewable Share"].mean().to_numpy(),
                "trung_vi_hoa_thach_quoc_gia_pct": nhom["Fossil Share"].median().to_numpy(),
            }
        )

        mau = bang["tong_san_luong_twh"]
        bang["ty_trong_tai_tao_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_tai_tao_twh"], mau
        )
        bang["ty_trong_hoa_thach_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_hoa_thach_twh"], mau
        )
        bang["ty_trong_thuy_dien_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_thuy_dien_twh"], mau
        )
        bang["ty_trong_gio_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_gio_twh"], mau
        )
        bang["ty_trong_mat_troi_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_mat_troi_twh"], mau
        )
        bang["ty_trong_hat_nhan_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_hat_nhan_twh"], mau
        )
        bang["ty_trong_tai_tao_khac_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_tai_tao_khac_twh"], mau
        )

        # Kiem tra pham vi 4 nguon chinh (Hydro + Wind + Solar + Fossil != 100%)
        cot_4_nguon = [
            "ty_trong_thuy_dien_khu_vuc_pct",
            "ty_trong_gio_khu_vuc_pct",
            "ty_trong_mat_troi_khu_vuc_pct",
            "ty_trong_hoa_thach_khu_vuc_pct",
        ]
        bang["tong_4_nguon_chinh_pct"] = tinh_tong(bang, cot_4_nguon)
        bang["phan_con_lai_pct"] = 100.0 - bang["tong_4_nguon_chinh_pct"]

        NHAT_KY.info(
            "Thong ke co cau theo nam xong: %d nam (%d-%d).",
            len(bang),
            int(bang["Year"].min()),
            int(bang["Year"].max()),
        )
        return bang

    def phan_tich_dich_chuyen_tai_tao_hoa_thach(
        self,
        bang_nam: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Tom tat muc thay doi ty trong tai tao va hoa thach trong giai doan.

        Tham so:
            bang_nam: Bang ket qua tu thong_ke_co_cau_theo_nam; None tu dong tinh.

        Tra ve:
            Tu dien chua cac chi so thay doi dau ky - cuoi ky va moc giao cat.

        Ngoai le:
            LoiDuLieuRong: Khi bang thong ke theo nam rong.
        """
        bang = self.thong_ke_co_cau_theo_nam() if bang_nam is None else bang_nam
        if bang.empty:
            raise LoiDuLieuRong("Bang thong ke theo nam rong.")

        bang = bang.sort_values("Year").reset_index(drop=True)
        dau = bang.iloc[0]
        cuoi = bang.iloc[-1]

        re_series = bang["ty_trong_tai_tao_khu_vuc_pct"].dropna()
        nam_dinh_re = int(bang.loc[re_series.idxmax(), "Year"]) if not re_series.empty else None
        re_dinh = float(re_series.max()) if not re_series.empty else float("nan")

        vuot = bang[
            bang["ty_trong_tai_tao_khu_vuc_pct"] > bang["ty_trong_hoa_thach_khu_vuc_pct"]
        ]
        nam_vuot = int(vuot.iloc[0]["Year"]) if not vuot.empty else None

        return {
            "nam_dau": int(dau["Year"]),
            "nam_cuoi": int(cuoi["Year"]),
            "tai_tao_dau_pct": round(float(dau["ty_trong_tai_tao_khu_vuc_pct"]), 2),
            "tai_tao_cuoi_pct": round(float(cuoi["ty_trong_tai_tao_khu_vuc_pct"]), 2),
            "thay_doi_tai_tao_pp": round(
                float(cuoi["ty_trong_tai_tao_khu_vuc_pct"] - dau["ty_trong_tai_tao_khu_vuc_pct"]),
                2,
            ),
            "hoa_thach_dau_pct": round(float(dau["ty_trong_hoa_thach_khu_vuc_pct"]), 2),
            "hoa_thach_cuoi_pct": round(float(cuoi["ty_trong_hoa_thach_khu_vuc_pct"]), 2),
            "thay_doi_hoa_thach_pp": round(
                float(
                    cuoi["ty_trong_hoa_thach_khu_vuc_pct"] - dau["ty_trong_hoa_thach_khu_vuc_pct"]
                ),
                2,
            ),
            "trung_vi_tai_tao_dau_pct": round(float(dau["trung_vi_tai_tao_quoc_gia_pct"]), 2),
            "trung_vi_tai_tao_cuoi_pct": round(float(cuoi["trung_vi_tai_tao_quoc_gia_pct"]), 2),
            "thay_doi_trung_vi_tai_tao_pp": round(
                float(
                    cuoi["trung_vi_tai_tao_quoc_gia_pct"] - dau["trung_vi_tai_tao_quoc_gia_pct"]
                ),
                2,
            ),
            "nam_tai_tao_cao_nhat": nam_dinh_re,
            "ty_trong_tai_tao_cao_nhat_pct": round(re_dinh, 2),
            "nam_tai_tao_vuot_hoa_thach": nam_vuot,
            "tong_4_nguon_trung_binh_pct": round(float(bang["tong_4_nguon_chinh_pct"].mean()), 2),
            "phan_con_lai_trung_binh_pct": round(float(bang["phan_con_lai_pct"].mean()), 2),
        }

    def tim_bien_dong_chu_y(
        self,
        bang_nam: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Tinh bien dong tung nam (diem phan tram) de phat hien nam dot bien.

        Tham so:
            bang_nam: Bang ket qua tu thong_ke_co_cau_theo_nam; None tu dong tinh.

        Tra ve:
            DataFrame ghi muc thay doi qua tung nam cho cac nguon chinh.

        Ngoai le:
            LoiDuLieuRong: Khi bang thong ke theo nam rong.
        """
        bang = self.thong_ke_co_cau_theo_nam() if bang_nam is None else bang_nam
        if bang.empty:
            raise LoiDuLieuRong("Bang thong ke theo nam rong.")

        bang = bang.sort_values("Year").reset_index(drop=True)
        ket_qua = pd.DataFrame(
            {
                "Year": bang["Year"],
                "so_quoc_gia": bang["so_quoc_gia"],
                "chenh_tai_tao_pp": bang["ty_trong_tai_tao_khu_vuc_pct"].diff(),
                "chenh_hoa_thach_pp": bang["ty_trong_hoa_thach_khu_vuc_pct"].diff(),
                "chenh_thuy_dien_pp": bang["ty_trong_thuy_dien_khu_vuc_pct"].diff(),
                "chenh_gio_pp": bang["ty_trong_gio_khu_vuc_pct"].diff(),
                "chenh_mat_troi_pp": bang["ty_trong_mat_troi_khu_vuc_pct"].diff(),
                "chenh_hat_nhan_pp": bang["ty_trong_hat_nhan_khu_vuc_pct"].diff(),
            }
        )
        return ket_qua

    def so_sanh_quoc_gia(
        self,
        nam_dau: int | None = None,
        nam_cuoi: int | None = None,
    ) -> pd.DataFrame:
        """So sanh ty trong dien tai tao va hoa thach cua cac quoc gia giua hai moc nam.

        Tham so:
            nam_dau: Nam moc ban dau; neu None lay nam nho nhat trong du lieu.
            nam_cuoi: Nam moc cuoi ky; neu None lay nam lon nhat trong du lieu.

        Tra ve:
            DataFrame xep hang cac quoc gia co mat o ca hai moc nam.

        Ngoai le:
            LoiDinhDangDuLieu: Khi nam_dau >= nam_cuoi hoac khong co du lieu o moc nam.
        """
        moc_dau = int(self._du_lieu["Year"].min()) if nam_dau is None else int(nam_dau)
        moc_cuoi = int(self._du_lieu["Year"].max()) if nam_cuoi is None else int(nam_cuoi)
        if moc_dau >= moc_cuoi:
            raise LoiDinhDangDuLieu(f"Moc nam so sanh khong hop le: {moc_dau} >= {moc_cuoi}.")

        bang_dau = self._du_lieu[self._du_lieu["Year"] == moc_dau].copy()
        bang_cuoi = self._du_lieu[self._du_lieu["Year"] == moc_cuoi].copy()
        if bang_dau.empty or bang_cuoi.empty:
            raise LoiDinhDangDuLieu(
                f"Khong du du lieu tai moc nam {moc_dau} hoac {moc_cuoi}."
            )

        bang_cuoi["hat_nhan_cuoi_pct"] = chia_phan_tram(
            self._lay_san_luong_nguon(bang_cuoi, "nuclear"),
            bang_cuoi["Total Generation"],
        )

        cot_dau = bang_dau[["iso3", "country", "Renewable Share", "Fossil Share"]].rename(
            columns={
                "Renewable Share": "tai_tao_dau_pct",
                "Fossil Share": "hoa_thach_dau_pct",
            }
        )
        cot_cuoi = bang_cuoi[
            [
                "iso3",
                "Total Generation",
                "Renewable Share",
                "Fossil Share",
                "Hydro Share",
                "Wind Share",
                "Solar Share",
                "hat_nhan_cuoi_pct",
            ]
        ].rename(
            columns={
                "Total Generation": "tong_san_luong_cuoi_twh",
                "Renewable Share": "tai_tao_cuoi_pct",
                "Fossil Share": "hoa_thach_cuoi_pct",
                "Hydro Share": "thuy_dien_cuoi_pct",
                "Wind Share": "gio_cuoi_pct",
                "Solar Share": "mat_troi_cuoi_pct",
            }
        )

        ket_qua = cot_dau.merge(cot_cuoi, on="iso3", how="inner")
        ket_qua["nam_dau"] = moc_dau
        ket_qua["nam_cuoi"] = moc_cuoi
        ket_qua["thay_doi_tai_tao_pp"] = ket_qua["tai_tao_cuoi_pct"] - ket_qua["tai_tao_dau_pct"]
        ket_qua["thay_doi_hoa_thach_pp"] = (
            ket_qua["hoa_thach_cuoi_pct"] - ket_qua["hoa_thach_dau_pct"]
        )
        return ket_qua.sort_values("thay_doi_tai_tao_pp", ascending=False).reset_index(drop=True)

    def chon_quoc_gia_tieu_bieu(
        self,
        bang_quoc_gia: pd.DataFrame | None = None,
        so_luong: int = 8,
    ) -> pd.DataFrame:
        """Chon nhom quoc gia dai dien (san luong lon, chuyen dich manh, hat nhan, hoa thach).

        Tham so:
            bang_quoc_gia: Bang ket qua tu so_sanh_quoc_gia; None tu dong tinh.
            so_luong: So quoc gia toi da can giu de so sanh/ve bieu do.

        Tra ve:
            DataFrame gom cac quoc gia tieu bieu, sap xep theo ty trong tai tao cuoi ky.

        Ngoai le:
            LoiDinhDangDuLieu: Khi so_luong <= 0.
        """
        if so_luong <= 0:
            raise LoiDinhDangDuLieu("so_luong phai la so nguyen duong.")
        bang = self.so_sanh_quoc_gia() if bang_quoc_gia is None else bang_quoc_gia
        if bang.empty:
            return bang

        tap_ma: list[str] = []
        # Lay nhom phat lon nhat, tang tai tao manh nhat, hat nhan cao nhat, hoa thach cao nhat
        cac_nhom = [
            bang.nlargest(3, "tong_san_luong_cuoi_twh"),
            bang.nlargest(2, "thay_doi_tai_tao_pp"),
            bang.nlargest(2, "tai_tao_cuoi_pct"),
            bang.nlargest(1, "hat_nhan_cuoi_pct"),
            bang.nlargest(2, "hoa_thach_cuoi_pct"),
        ]
        for nhom in cac_nhom:
            for ma in nhom["iso3"].tolist():
                if ma not in tap_ma:
                    tap_ma.append(ma)
                if len(tap_ma) >= so_luong:
                    break
            if len(tap_ma) >= so_luong:
                break

        ket_qua = bang[bang["iso3"].isin(tap_ma)].copy()
        return ket_qua.sort_values("tai_tao_cuoi_pct", ascending=False).reset_index(drop=True)

    def luu_ket_qua_bang(
        self,
        bang_nam: pd.DataFrame,
        bang_bien_dong: pd.DataFrame,
        bang_quoc_gia: pd.DataFrame,
        thu_muc_ra: str | Path | None = None,
    ) -> dict[str, Path]:
        """Luu cac bang thong ke xu huong theo nam ra dinh dang CSV.

        Tham so:
            bang_nam: Bang thong ke co cau theo nam.
            bang_bien_dong: Bang bien dong tung nam (YoY).
            bang_quoc_gia: Bang so sanh cac quoc gia dau ky - cuoi ky.
            thu_muc_ra: Thu muc dich; neu None se luu vao ket_qua/phan_tich_nam/.

        Tra ve:
            Tu dien anh xa ten bang voi duong dan tep CSV da luu.

        Ngoai le:
            LoiDuLieuRong: Khi co bang trong can luu.
        """
        cac_bang = {
            "co_cau_theo_nam": bang_nam,
            "bien_dong_theo_nam": bang_bien_dong,
            "so_sanh_quoc_gia": bang_quoc_gia,
        }
        for ten, bang in cac_bang.items():
            if bang.empty:
                raise LoiDuLieuRong(f"Khong the luu bang '{ten}' vi dang rong.")

        dich = self._thu_muc_ket_qua if thu_muc_ra is None else Path(thu_muc_ra)
        dich.mkdir(parents=True, exist_ok=True)

        duong_dan_ra: dict[str, Path] = {}
        for ten, bang in cac_bang.items():
            tep = dich / f"{ten}.csv"
            bang.round(4).to_csv(tep, index=False, encoding="utf-8")
            duong_dan_ra[ten] = tep

        NHAT_KY.info("Da luu %d bang phan tich theo nam tai '%s'.", len(duong_dan_ra), dich)
        return duong_dan_ra


def phan_tich_xu_huong_nam(
    df_nam: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Ham vo mong chay tron bo phan tich xu huong theo nam (khong ghi tep).

    Tham so:
        df_nam: Bang du lieu Ember Yearly da tinh ty trong tu Giai doan 2.
        cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

    Tra ve:
        Tu dien gom bang_nam, tom_tat, bang_bien_dong, bang_quoc_gia, quoc_gia_tieu_bieu.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_pt = PhanTichXuHuongNam(df_nam=df_nam, cau_hinh=cau_hinh)
    bang_nam = bo_pt.thong_ke_co_cau_theo_nam()
    tom_tat = bo_pt.phan_tich_dich_chuyen_tai_tao_hoa_thach(bang_nam)
    bang_bien_dong = bo_pt.tim_bien_dong_chu_y(bang_nam)
    bang_quoc_gia = bo_pt.so_sanh_quoc_gia()
    tieu_bieu = bo_pt.chon_quoc_gia_tieu_bieu(bang_quoc_gia)
    return {
        "bang_nam": bang_nam,
        "tom_tat": tom_tat,
        "bang_bien_dong": bang_bien_dong,
        "bang_quoc_gia": bang_quoc_gia,
        "quoc_gia_tieu_bieu": tieu_bieu,
    }
