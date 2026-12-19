"""Ve cac bieu do phan tich co cau nguon dien va ty trong tai tao theo nhom GDP.
Truc quan hoa co cau nguon dien va xu huong ty trong tai tao theo mua.
Ve cac bieu do phan tich xu huong co cau nguon dien theo nam (2000-2025).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  

from .cau_hinh import QuanLyCauHinh  
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot  
from .phan_tich import (  
    DUONG_DAN_CAU_HINH_MAC_DINH,
    PhanTichNhomGdp,
    PhanTichXuHuongNam,
    _doc_cau_hinh,
    _doc_chuoi,
    _doc_ds_chuoi,
    _kiem_tra_so_nguyen,
    _lay_muc,
    tai_cau_hinh,
)

NHAT_KY = logging.getLogger(__name__)

MAU_NHOM_GDP: dict[str, str] = {
    "Q1_thap": "#d62728",
    "Q2_trung_binh_thap": "#ff7f0e",
    "Q3_trung_binh_cao": "#1f77b4",
    "Q4_cao": "#2ca02c",
}
NHAN_HIEN_THI_GDP: dict[str, str] = {
    "Q1_thap": "Q1 (Thap)",
    "Q2_trung_binh_thap": "Q2 (Trung binh thap)",
    "Q3_trung_binh_cao": "Q3 (Trung binh cao)",
    "Q4_cao": "Q4 (Cao)",
}
MAU_NGUON_MAC_DINH: dict[str, str] = {
    "Hydro Share": "#1f77b4",
    "Wind Share": "#17becf",
    "Solar Share": "#f2a900",
    "Fossil Share": "#595959",
}
NHAN_NGUON_MAC_DINH: dict[str, str] = {
    "Hydro Share": "Thuy dien (Hydro)",
    "Wind Share": "Gio (Wind)",
    "Solar Share": "Mat troi (Solar)",
    "Fossil Share": "Hoa thach (Fossil)",
}

#-------------------------------------------------------------------


class VeBieuDoGdp:
    """Ve va xuat tep PNG cac bieu do phan tich co cau nguon dien theo nhom GDP.

    Tham so:
        thu_muc_ra: Thu muc luu tep PNG; neu None lay `<ket_qua>/phan_tich_gdp`.
        cau_hinh: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong VeBieuDoGdp.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh hoac gia tri dpi khong hop le.
    """

    def __init__(
        self,
        thu_muc_ra: str | Path | None = None,
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo ve bieu do nhom GDP voi dpi, bang mau va thu muc tu YAML.

        Tham so:
            thu_muc_ra: Thu muc xuat bieu do; neu None doc tu cau_hinh.yaml.
            cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi gia tri dpi nho hon nguong toi thieu hoac sai kieu.
        """
        self._cau_hinh = self._doc_cau_hinh(cau_hinh)
        self._dpi = self._lay_dpi(self._cau_hinh)
        self._thu_muc_ra = self._xac_dinh_thu_muc(thu_muc_ra, self._cau_hinh)
        self._nhan_nhom_gdp = self._lay_nhan_nhom_gdp(self._cau_hinh)
        bieu_do_cfg = self._cau_hinh.get("bieu_do", {})
        if not isinstance(bieu_do_cfg, dict):
            bieu_do_cfg = {}
        self._mau_nguon = dict(bieu_do_cfg.get("mau_nguon", MAU_NGUON_MAC_DINH))
        self._nhan_nguon = dict(bieu_do_cfg.get("nhan_nguon", NHAN_NGUON_MAC_DINH))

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
    def _lay_dpi(cau_hinh: dict[str, Any]) -> int:
        """Doc dpi tu cau_hinh.yaml va dam bao dat nguong toi thieu (>= 150 dpi)."""
        bieu_do = cau_hinh.get("bieu_do", {})
        dpi_toi_thieu = int(
            bieu_do.get("dpi_toi_thieu", 150) if isinstance(bieu_do, dict) else 150
        )
        dpi_raw = bieu_do.get("dpi", 150) if isinstance(bieu_do, dict) else 150
        if isinstance(dpi_raw, bool) or not isinstance(dpi_raw, int):
            raise LoiDinhDangDuLieu("Gia tri 'bieu_do.dpi' phai la so nguyen.")
        if dpi_raw < dpi_toi_thieu:
            raise LoiDinhDangDuLieu(
                f"Gia tri dpi ({dpi_raw}) phai lon hon hoac bang {dpi_toi_thieu}."
            )
        return dpi_raw

    @staticmethod
    def _xac_dinh_thu_muc(
        thu_muc_ra: str | Path | None,
        cau_hinh: dict[str, Any],
    ) -> Path:
        """Xac dinh thu muc xuat hinh anh PNG."""
        if thu_muc_ra is not None:
            return Path(thu_muc_ra)
        duong_dan = cau_hinh.get("duong_dan", {})
        if isinstance(duong_dan, dict) and duong_dan.get("phan_tich_gdp"):
            return Path(str(duong_dan["phan_tich_gdp"]))
        ket_qua = (
            str(duong_dan.get("ket_qua", "ket_qua"))
            if isinstance(duong_dan, dict)
            else "ket_qua"
        )
        return Path(ket_qua) / "phan_tich_gdp"

    @staticmethod
    def _lay_nhan_nhom_gdp(cau_hinh: dict[str, Any]) -> list[str]:
        """Lay thu tu nhan nhom GDP Q1-Q4 tu cau_hinh.yaml."""
        phan_tich = cau_hinh.get("phan_tich", {})
        nhom = (
            phan_tich.get("nhom_gdp", {}).get("nhan")
            if isinstance(phan_tich, dict)
            and isinstance(phan_tich.get("nhom_gdp"), dict)
            else None
        )
        if isinstance(nhom, list) and len(nhom) >= 2:
            return [str(ten).strip() for ten in nhom]
        return list(NHAN_HIEN_THI_GDP.keys())

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        thu_muc_ra: str | Path | None = None,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> VeBieuDoGdp:
        """Tao VeBieuDoGdp tu duong dan tep cau_hinh.yaml.

        Tham so:
            thu_muc_ra: Thu muc dich; neu None se lay tu cau_hinh.yaml.
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong VeBieuDoGdp.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
            LoiDinhDangDuLieu: Khi dpi trong cau hinh khong hop le.
        """
        return cls(thu_muc_ra=thu_muc_ra, cau_hinh=QuanLyCauHinh(duong_dan))

    @property
    def dpi(self) -> int:
        """Tra ve do phan giai dpi dung khi xuat tep PNG.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen dpi (>= 150).

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._dpi

    @property
    def thu_muc_ra(self) -> Path:
        """Tra ve duong dan thu muc dich luu cac tep hinh PNG.

        Tham so:
            Khong co tham so.

        Tra ve:
            Doi tuong Path tro toi thu muc dich.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._thu_muc_ra

    def __repr__(self) -> str:
        """Tra ve chuoi bieu dien ngan gon cua VeBieuDoGdp.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi mo ta thu muc ra va gia tri dpi.

        Ngoai le:
            Khong phat ngoai le.
        """
        return f"VeBieuDoGdp(thu_muc_ra='{self._thu_muc_ra}', dpi={self._dpi})"

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai VeBieuDoGdp theo thu muc ra va do phan giai dpi.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop, cung thu muc ra va cung dpi.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._thu_muc_ra == doi_tuong_khac._thu_muc_ra
            and self._dpi == doi_tuong_khac._dpi
        )

    @staticmethod
    def _kiem_tra_bang(df: pd.DataFrame, cot_bat_buoc: list[str], ten: str) -> None:
        """Kiem tra bang khong rong va du cot bat buoc truoc khi ve bieu do."""
        if df is None or df.empty:
            raise LoiDuLieuRong(f"Bang du lieu '{ten}' bi rong, khong the ve bieu do.")
        thieu = [c for c in cot_bat_buoc if c not in df.columns]
        if thieu:
            raise LoiThieuCot(
                f"Bang '{ten}' thieu cac cot bat buoc: {', '.join(thieu)}."
            )

    def _luu_hinh(self, fig: plt.Figure, ten_tep: str) -> Path:
        """Luu doi tuong Figure ra tep PNG voi dpi cau hinh va dong Figure."""
        self._thu_muc_ra.mkdir(parents=True, exist_ok=True)
        duong_dan = self._thu_muc_ra / ten_tep
        fig.savefig(duong_dan, dpi=self._dpi, bbox_inches="tight")
        plt.close(fig)
        NHAT_KY.info("Da xuat bieu do '%s' (dpi=%d).", duong_dan, self._dpi)
        return duong_dan

    def ve_trung_vi_tai_tao_theo_nhom_gdp(
        self,
        bang_trung_vi: pd.DataFrame,
        ten_tep: str = "b1_trung_vi_tai_tao_theo_nhom_gdp.png",
    ) -> Path:
        """Ve bieu do duong trung vi ty trong dien tai tao theo nhom GDP qua cac nam.

        Tham so:
            bang_trung_vi: Bang ket qua tu PhanTichNhomGdp.trung_vi_tai_tao_theo_nam().
            ten_tep: Ten tep PNG xuat ra trong thu muc dich.

        Tra ve:
            Doi tuong Path tro toi tep PNG vua tao.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu rong.
            LoiThieuCot: Khi thieu cot Year, gdp_tier hoac trung_vi_tai_tao_pct.
        """
        self._kiem_tra_bang(
            bang_trung_vi,
            ["Year", "gdp_tier", "trung_vi_tai_tao_pct"],
            "trung_vi_tai_tao_theo_nam",
        )
        nam_dau = int(bang_trung_vi["Year"].min())
        nam_cuoi = int(bang_trung_vi["Year"].max())

        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        nhom_co_du_lieu: list[str] = []
        for nhom in self._nhan_nhom_gdp:
            con = bang_trung_vi[bang_trung_vi["gdp_tier"] == nhom].sort_values("Year")
            if con.empty:
                continue
            nhom_co_du_lieu.append(nhom)
            ax.plot(
                con["Year"],
                con["trung_vi_tai_tao_pct"],
                marker="o",
                linewidth=2.0,
                markersize=4.5,
                color=MAU_NHOM_GDP.get(nhom),
                label=NHAN_HIEN_THI_GDP.get(nhom, nhom),
            )

        if not nhom_co_du_lieu:
            plt.close(fig)
            raise LoiDuLieuRong("Khong co nhom GDP hop le nao de ve bieu do.")

        gia_tri_max = float(bang_trung_vi["trung_vi_tai_tao_pct"].max())
        ax.set_ylim(0, min(105.0, max(10.0, gia_tri_max * 1.15)))
        ax.set_title(
            f"Trung vi ty trong dien tai tao theo nhom GDP ({nam_dau}-{nam_cuoi})",
            fontsize=12.5,
            fontweight="bold",
        )
        ax.set_xlabel("Nam")
        ax.set_ylabel("Trung vi ty trong dien tai tao (%)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(title="Nhom GDP (PPP 2021)", loc="best")
        fig.tight_layout()
        return self._luu_hinh(fig, ten_tep)

    def _chon_cot_chenh_lech(self, bang_chenh_lech: pd.DataFrame) -> tuple[str, str]:
        """Chon cot chenh lech Q4-Q1 neu co, nguoc lai dung cap cao-thap hien co."""
        if bang_chenh_lech["chenh_lech_q4_q1_diem_pt"].notna().any():
            return (
                "chenh_lech_q4_q1_diem_pt",
                f"{self._nhan_nhom_gdp[-1]} - {self._nhan_nhom_gdp[0]}",
            )
        cot_phu = "chenh_lech_cao_thap_hien_co_diem_pt"
        if cot_phu in bang_chenh_lech.columns and bang_chenh_lech[cot_phu].notna().any():
            dong_dau = bang_chenh_lech.dropna(subset=[cot_phu]).iloc[0]
            nhan_cap = (
                f"{dong_dau.get('nhom_cao_hien_co', 'Cao')} - "
                f"{dong_dau.get('nhom_thap_hien_co', 'Thap')} (khong co Q1)"
            )
            return cot_phu, nhan_cap
        raise LoiDuLieuRong("Khong co gia tri chenh lech hop le de ve bieu do.")

    def ve_chenh_lech_tai_tao_gdp(
        self,
        bang_chenh_lech: pd.DataFrame,
        ten_tep: str = "b2_chenh_lech_tai_tao_theo_nhom_gdp.png",
    ) -> Path:
        """Ve bieu do chenh lech trung vi ty trong tai tao (diem phan tram) qua cac nam.

        Uu tien hien thi chenh lech Q4 - Q1 neu co du du lieu; neu thieu Q1 se hien
        thi minh bach cap nhom cao nhat - thap nhat hien co.

        Tham so:
            bang_chenh_lech: Bang tu PhanTichNhomGdp.chenh_lech_q4_q1_theo_nam().
            ten_tep: Ten tep PNG xuat ra trong thu muc dich.

        Tra ve:
            Doi tuong Path tro toi tep PNG vua tao.

        Ngoai le:
            LoiDuLieuRong: Khi bang rong hoac khong co gia tri chenh lech hop le.
            LoiThieuCot: Khi thieu cot Year hoac cot chenh lech.
        """
        self._kiem_tra_bang(
            bang_chenh_lech,
            ["Year", "chenh_lech_q4_q1_diem_pt"],
            "chenh_lech_q4_q1",
        )
        cot_ve, nhan_cap = self._chon_cot_chenh_lech(bang_chenh_lech)

        hop_le = bang_chenh_lech.dropna(subset=[cot_ve]).sort_values("Year")
        nam_dau, nam_cuoi = int(hop_le["Year"].min()), int(hop_le["Year"].max())
        gia_tri = hop_le[cot_ve].to_numpy(dtype=float)
        mau_cot = ["#2ca02c" if v >= 0 else "#d62728" for v in gia_tri]
        trung_vi = float(np.median(gia_tri))

        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        ax.bar(
            hop_le["Year"],
            gia_tri,
            color=mau_cot,
            alpha=0.82,
            width=0.72,
            label=f"Chenh lech {nhan_cap}",
        )
        ax.axhline(0.0, color="#222222", linewidth=1.1, linestyle="-")
        ax.axhline(
            trung_vi,
            color="#1f77b4",
            linewidth=1.6,
            linestyle="--",
            label=f"Trung vi ca giai doan ({trung_vi:+.2f} diem %)",
        )

        ax.set_title(
            f"Bien dong chenh lech trung vi ty trong tai tao: "
            f"{nhan_cap} ({nam_dau}-{nam_cuoi})",
            fontsize=12.0,
            fontweight="bold",
        )
        ax.set_xlabel("Nam")
        ax.set_ylabel("Chenh lech ty trong tai tao (diem phan tram)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.legend(loc="best")
        fig.tight_layout()
        return self._luu_hinh(fig, ten_tep)

    @staticmethod
    def _gan_nhan_gia_tri_cot(ax: plt.Axes, cac_cot: Any) -> None:
        """Ghi nhan phan tram len dinh cac cot co chieu cao >= 1%."""
        for thanh in cac_cot:
            h = thanh.get_height()
            if h >= 1.0:
                ax.text(
                    thanh.get_x() + thanh.get_width() / 2.0,
                    h + 0.8,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )

    _COT_NGUON_TRUNG_VI: tuple[tuple[str, str], ...] = (
        ("hydro_trung_vi_pct", "Hydro Share"),
        ("wind_trung_vi_pct", "Wind Share"),
        ("solar_trung_vi_pct", "Solar Share"),
        ("fossil_trung_vi_pct", "Fossil Share"),
    )

    def ve_co_cau_nguon_theo_nhom_gdp(
        self,
        bang_co_cau: pd.DataFrame,
        ten_tep: str = "b3_co_cau_nguon_dien_theo_nhom_gdp.png",
        pham_vi_nam: tuple[int, int] = (2000, 2025),
    ) -> Path:
        """Ve bieu do cot nhom so sanh 4 nguon dien chinh giua cac nhom GDP.

        Tham so:
            bang_co_cau: Bang tu PhanTichNhomGdp.so_sanh_co_cau_nguon_theo_nhom().
            ten_tep: Ten tep PNG xuat ra trong thu muc dich.
            pham_vi_nam: Cap (nam_dau, nam_cuoi) de ghi ro tren tieu de bieu do.

        Tra ve:
            Doi tuong Path tro toi tep PNG vua tao.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu rong.
            LoiThieuCot: Khi thieu cot gdp_tier hoac cot 4 nguon dien chinh.
        """
        cot_nguon = self._COT_NGUON_TRUNG_VI
        self._kiem_tra_bang(
            bang_co_cau,
            ["gdp_tier"] + [c for c, _ in cot_nguon],
            "co_cau_nguon_theo_nhom",
        )

        x = np.arange(len(bang_co_cau), dtype=float)
        do_rong = 0.78 / len(cot_nguon)

        fig, ax = plt.subplots(figsize=(10.5, 6.0))
        gia_tri_max = 0.0
        for idx, (cot_tv, khoa_share) in enumerate(cot_nguon):
            vi_tri = x + (idx - (len(cot_nguon) - 1) / 2.0) * do_rong
            chieu_cao = bang_co_cau[cot_tv].to_numpy(dtype=float)
            gia_tri_max = max(gia_tri_max, float(np.nanmax(chieu_cao)))
            cac_cot = ax.bar(
                vi_tri,
                chieu_cao,
                width=do_rong,
                color=self._mau_nguon.get(khoa_share, MAU_NGUON_MAC_DINH[khoa_share]),
                label=self._nhan_nguon.get(khoa_share, NHAN_NGUON_MAC_DINH[khoa_share]),
            )
            self._gan_nhan_gia_tri_cot(ax, cac_cot)

        nhan_truc_x = [
            NHAN_HIEN_THI_GDP.get(str(nhom), str(nhom))
            for nhom in bang_co_cau["gdp_tier"]
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(nhan_truc_x)
        ax.set_ylim(0, min(105.0, max(10.0, gia_tri_max * 1.18)))
        ax.set_title(
            f"So sanh trung vi ty trong 4 nguon dien chinh theo nhom GDP "
            f"({pham_vi_nam[0]}-{pham_vi_nam[1]})",
            fontsize=12.0,
            fontweight="bold",
        )
        ax.set_xlabel("Nhom GDP binh quan dau nguoi (PPP 2021)")
        ax.set_ylabel("Trung vi ty trong san luong dien (%)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.legend(title="Nguon phat dien", loc="best")
        fig.text(
            0.01,
            0.01,
            "Ghi chu: Tong 4 nguon chinh khong mac dinh bang 100% do con dien hat nhan, "
            "sinh khoi va tai tao khac.",
            fontsize=8.5,
            style="italic",
            color="#444444",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        return self._luu_hinh(fig, ten_tep)

    @staticmethod
    def _xac_dinh_pham_vi_nam(
        bang_trung_vi: pd.DataFrame,
        pham_vi_nam: tuple[int, int] | None,
    ) -> tuple[int, int]:
        """Xac dinh khoang nam dau-cuoi tu tham so hoac du lieu hop le."""
        if pham_vi_nam is not None:
            return int(pham_vi_nam[0]), int(pham_vi_nam[1])
        VeBieuDoGdp._kiem_tra_bang(
            bang_trung_vi,
            ["Year", "gdp_tier", "trung_vi_tai_tao_pct"],
            "trung_vi_tai_tao_theo_nam",
        )
        nam_so = pd.to_numeric(bang_trung_vi["Year"], errors="coerce").dropna()
        if nam_so.empty:
            raise LoiDinhDangDuLieu("Cot 'Year' khong co gia tri nam hop le.")
        return int(nam_so.min()), int(nam_so.max())

    def ve_tat_ca(
        self,
        bang_trung_vi: pd.DataFrame,
        bang_chenh_lech: pd.DataFrame,
        bang_co_cau: pd.DataFrame,
        pham_vi_nam: tuple[int, int] | None = None,
    ) -> list[Path]:
        """Ve va luu day du 3 bieu do phan tich theo nhom GDP.

        Tham so:
            bang_trung_vi: Bang trung vi tai tao theo nhom GDP va nam.
            bang_chenh_lech: Bang chenh lech Q4-Q1 (va cao-thap hien co) theo nam.
            bang_co_cau: Bang so sanh 4 nguon dien chinh giua cac nhom GDP.
            pham_vi_nam: Khoang nam ghi tren tieu de; neu None tu tinh tu bang_trung_vi.

        Tra ve:
            Danh sach 3 doi tuong Path tro toi cac tep PNG da luu.

        Ngoai le:
            LoiDuLieuRong: Khi bat ky bang dau vao nao bi rong.
            LoiThieuCot: Khi bang dau vao thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot 'Year' khong co gia tri hop le.
        """
        khoang_nam = self._xac_dinh_pham_vi_nam(bang_trung_vi, pham_vi_nam)
        return [
            self.ve_trung_vi_tai_tao_theo_nhom_gdp(bang_trung_vi),
            self.ve_chenh_lech_tai_tao_gdp(bang_chenh_lech),
            self.ve_co_cau_nguon_theo_nhom_gdp(
                bang_co_cau, pham_vi_nam=khoang_nam
            ),
        ]


def ve_bieu_do_gdp(
    bang_trung_vi: pd.DataFrame,
    bang_chenh_lech: pd.DataFrame,
    bang_co_cau: pd.DataFrame,
    thu_muc_ra: str | Path | None = None,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> list[Path]:
    """Ham vo mong ve toan bo 3 bieu do phan tich nhom GDP ra tep PNG.

    Tham so:
        bang_trung_vi: Bang trung vi ty trong tai tao theo nhom GDP va nam.
        bang_chenh_lech: Bang chenh lech ty trong tai tao theo nam.
        bang_co_cau: Bang so sanh co cau 4 nguon dien chinh giua cac nhom GDP.
        thu_muc_ra: Thu muc xuat tep PNG; neu None lay tu cau_hinh.yaml.
        cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

    Tra ve:
        Danh sach duong dan cac tep PNG da tao.

    Ngoai le:
        LoiDuLieuRong: Khi bang dau vao rong.
        LoiThieuCot: Khi bang dau vao thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi gia tri dpi, nam hoac cau hinh khong hop le.
    """
    bo_ve = VeBieuDoGdp(thu_muc_ra=thu_muc_ra, cau_hinh=cau_hinh)
    return bo_ve.ve_tat_ca(
        bang_trung_vi=bang_trung_vi,
        bang_chenh_lech=bang_chenh_lech,
        bang_co_cau=bang_co_cau,
        pham_vi_nam=None,
    )

#-------------------------------------------------------------------


class BieuDoPhanTichMua:
    """Ve va xuat 2 bieu do phan tich theo mua (PNG) bang tham so tu cau_hinh.yaml.

    Gom: (1) bieu do so sanh co cau nguon dien giua cac mua va (2) bieu do xu huong
    ty trong dien tai tao theo mua qua cac nam. Truc tung bat dau tu 0, co nhan
    truc, don vi, chu giai va khong dung plt.show().

    Tham so:
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong BieuDoPhanTichMua.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh thieu tham so hoac sai kieu/gia tri.
        CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap YAML.
    """

    def __init__(
        self,
        config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo ve bieu do phan tich mua tu cau_hinh.yaml.

        Tham so:
            config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu tham so bat buoc.
            CauHinhError: Khi tep cau hinh khong hop le.
        """
        self.config: dict[str, Any] = _doc_cau_hinh(config)

        bd_cfg = _lay_muc(self.config, "bieu_do")
        pt_cfg = _lay_muc(self.config, "phan_tich")
        dd_cfg = _lay_muc(self.config, "duong_dan")
        tep_cfg = _lay_muc(self.config, "tep_du_lieu")

        dpi_min = _kiem_tra_so_nguyen(bd_cfg.get("dpi_toi_thieu"), "bieu_do.dpi_toi_thieu")
        self._dpi = _kiem_tra_so_nguyen(bd_cfg.get("dpi"), "bieu_do.dpi", toi_thieu=dpi_min)

        self._cot_nguon = _doc_ds_chuoi(
            bd_cfg, "cot_nguon_so_sanh", "bieu_do.cot_nguon_so_sanh"
        )
        kt_cfg = _lay_muc(bd_cfg, "kich_thuoc_hinh")
        self._kt_so_sanh = self._doc_kich_thuoc(
            kt_cfg, "so_sanh_mua", "bieu_do.kich_thuoc_hinh.so_sanh_mua"
        )
        self._kt_xu_huong = self._doc_kich_thuoc(
            kt_cfg, "xu_huong_mua", "bieu_do.kich_thuoc_hinh.xu_huong_mua"
        )

        self._mau_nguon = self._doc_tu_dien(bd_cfg, "mau_nguon", "bieu_do.mau_nguon")
        self._nhan_nguon = self._doc_tu_dien(bd_cfg, "nhan_nguon", "bieu_do.nhan_nguon")
        self._mau_mua = self._doc_tu_dien(bd_cfg, "mau_mua", "bieu_do.mau_mua")
        self._ky_hieu_mua = self._doc_tu_dien(bd_cfg, "ky_hieu_mua", "bieu_do.ky_hieu_mua")

        bang_mua = _lay_muc(pt_cfg, "mua")
        if not bang_mua:
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich.mua' trong cau hinh.")
        try:
            self._quy_uoc_mua = {
                int(str(k).strip()): str(v).strip() for k, v in bang_mua.items()
            }
        except ValueError as exc:
            raise LoiDinhDangDuLieu(
                "Khoa thang trong 'phan_tich.mua' phai la so nguyen."
            ) from exc

        thu_tu_raw = _doc_ds_chuoi(pt_cfg, "thu_tu_mua", "phan_tich.thu_tu_mua")
        if set(thu_tu_raw) != set(self._quy_uoc_mua.values()):
            raise LoiDinhDangDuLieu(
                "Danh sach 'phan_tich.thu_tu_mua' khong khop 'phan_tich.mua'."
            )
        self._thu_tu_mua = thu_tu_raw

        self._thu_muc_mac_dinh = Path(
            _doc_chuoi(dd_cfg, "phan_tich_mua", "duong_dan.phan_tich_mua")
        )
        self._ten_tep_so_sanh = _doc_chuoi(
            tep_cfg, "bieu_do_so_sanh_mua", "tep_du_lieu.bieu_do_so_sanh_mua"
        )
        self._ten_tep_xu_huong = _doc_chuoi(
            tep_cfg, "bieu_do_xu_huong_mua", "tep_du_lieu.bieu_do_xu_huong_mua"
        )

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> BieuDoPhanTichMua:
        """Khoi tao BieuDoPhanTichMua tu tep cau_hinh.yaml.

        Tham so:
            duong_dan: Duong dan tuong doi toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong BieuDoPhanTichMua.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap.
            LoiDinhDangDuLieu: Khi tham so trong cau hinh khong hop le.
        """
        return cls(config=QuanLyCauHinh(duong_dan))

    @property
    def dpi(self) -> int:
        """Tra ve do phan giai DPI dung de xuat tep PNG.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen DPI doc tu cau_hinh.yaml.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._dpi

    @property
    def thu_tu_mua(self) -> list[str]:
        """Tra ve danh sach cac mua theo thu tu hien thi nhat quan.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach ten mua.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._thu_tu_mua)

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon BieuDoPhanTichMua.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi DPI va thu tu mua.

        Ngoai le:
            Khong phat ngoai le.
        """
        return f"BieuDoPhanTichMua(dpi={self._dpi}, mua={self._thu_tu_mua})"

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BieuDoPhanTichMua theo DPI va quy uoc mua.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop, cung DPI va cung quy uoc mua.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._dpi == doi_tuong_khac._dpi
            and self._quy_uoc_mua == doi_tuong_khac._quy_uoc_mua
            and self._thu_tu_mua == doi_tuong_khac._thu_tu_mua
        )

    @staticmethod
    def _doc_tu_dien(muc: dict[str, Any], khoa: str, nhan: str) -> dict[str, str]:
        """Doc tu dien anh xa chuoi -> chuoi tu cau hinh YAML."""
        td = muc.get(khoa)
        if not isinstance(td, dict) or not td:
            raise LoiDinhDangDuLieu(f"Thieu tu dien '{nhan}' trong cau hinh.")
        return {str(k).strip(): str(v).strip() for k, v in td.items()}

    @staticmethod
    def _doc_kich_thuoc(
        muc: dict[str, Any], khoa: str, nhan: str
    ) -> tuple[float, float]:
        """Doc cap kich thuoc [rong, cao] > 0 tu cau hinh YAML."""
        gt = muc.get(khoa)
        if not isinstance(gt, (list, tuple)) or len(gt) != 2:
            raise LoiDinhDangDuLieu(f"Gia tri '{nhan}' phai la [rong, cao].")
        rong, cao = gt[0], gt[1]
        if (
            isinstance(rong, bool)
            or isinstance(cao, bool)
            or not isinstance(rong, (int, float))
            or not isinstance(cao, (int, float))
            or float(rong) <= 0.0
            or float(cao) <= 0.0
        ):
            raise LoiDinhDangDuLieu(f"Kich thuoc '{nhan}' phai la hai so duong.")
        return (float(rong), float(cao))

    @staticmethod
    def _kiem_tra_bang(df: pd.DataFrame, cot_can: list[str], ten: str) -> None:
        """Kiem tra bang khong rong va du cac cot bat buoc."""
        if df is None or df.empty:
            raise LoiDuLieuRong(f"{ten} bi rong, khong the ve bieu do.")
        thieu = [c for c in cot_can if c not in df.columns]
        if thieu:
            raise LoiThieuCot(f"{ten} thieu cot bat buoc: {', '.join(thieu)}.")

    def _nhan_truc_mua(self, ten_mua: str) -> str:
        """Tao nhan truc hoanh kem quy uoc thang cho tung mua."""
        ds = sorted(t for t, m in self._quy_uoc_mua.items() if m == ten_mua)
        if 12 in ds and 1 in ds:
            ds = [t for t in ds if t >= 10] + [t for t in ds if t < 10]
        return f"{ten_mua}\n({','.join(f'T{t}' for t in ds)})" if ds else ten_mua

    def _luu_hinh(self, fig: Figure, duong_dan_ra: str | Path) -> Path:
        """Ket xuat Figure ra tep PNG bang FigureCanvasAgg va tra ve Path."""
        dich = Path(duong_dan_ra)
        dich.parent.mkdir(parents=True, exist_ok=True)
        FigureCanvasAgg(fig).draw()
        fig.savefig(dich, dpi=self._dpi, bbox_inches="tight", facecolor="white")
        NHAT_KY.info("Da luu bieu do tai '%s' (dpi=%d).", dich, self._dpi)
        return dich

    def ve_so_sanh_co_cau_theo_mua(
        self,
        bang_theo_mua: pd.DataFrame,
        duong_dan_ra: str | Path,
    ) -> Path:
        """Ve bieu do cot nhom so sanh ty trong thuy dien, gio, mat troi va hoa thach.

        Tham so:
            bang_theo_mua: Bang tong hop tu PhanTichTheoMua.tong_hop_co_cau_theo_mua.
            duong_dan_ra: Duong dan tep PNG dau ra.

        Tra ve:
            Doi tuong Path tro toi tep bieu do PNG da luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot Season hoac cot ty trong nguon chinh.
            LoiDinhDangDuLieu: Khi cac cot ty trong toan gia tri thieu.
        """
        cot_nguon = list(self._cot_nguon)
        self._kiem_tra_bang(bang_theo_mua, ["Season"] + cot_nguon, "Bang co cau mua")

        thu_tu_map = {m: i for i, m in enumerate(self._thu_tu_mua)}
        df = bang_theo_mua.copy()
        df["_tt"] = df["Season"].map(lambda s: thu_tu_map.get(str(s), 999))
        df = df.sort_values("_tt").drop(columns=["_tt"]).reset_index(drop=True)

        for col in cot_nguon:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[cot_nguon].isna().all().all():
            raise LoiDinhDangDuLieu("Cac cot ty trong nguon chinh toan gia tri thieu.")

        fig = Figure(figsize=self._kt_so_sanh)
        ax = fig.add_subplot(1, 1, 1)

        vi_tri = np.arange(len(df))
        so_nguon = len(cot_nguon)
        do_rong = 0.76 / so_nguon
        gia_tri_max = float(np.nanmax(df[cot_nguon].to_numpy(dtype=float)))

        for idx, col in enumerate(cot_nguon):
            lech = (idx - (so_nguon - 1) / 2.0) * do_rong
            cac_cot = ax.bar(
                vi_tri + lech,
                df[col].fillna(0.0).to_numpy(dtype=float),
                width=do_rong * 0.92,
                label=self._nhan_nguon.get(col, col),
                color=self._mau_nguon.get(col, "#4c72b0"),
                edgecolor="white",
                linewidth=0.6,
            )
            for thanh, val in zip(cac_cot, df[col]):
                if pd.notna(val):
                    ax.text(
                        thanh.get_x() + thanh.get_width() / 2.0,
                        thanh.get_height() + max(gia_tri_max * 0.015, 0.4),
                        f"{val:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color="#222222",
                    )

        ax.set_title(
            "So sanh ty trong cac nguon dien chinh giua cac mua (trong so san luong)",
            fontsize=12.5,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Mua (quy uoc thang trong nam)", fontsize=10.5)
        ax.set_ylabel("Ty trong san luong dien noi dia (%)", fontsize=10.5)
        ax.set_xticks(vi_tri)
        ax.set_xticklabels([self._nhan_truc_mua(str(m)) for m in df["Season"]])
        ax.set_ylim(0.0, max(gia_tri_max * 1.22, 10.0))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(title="Sources", frameon=True, ncol=2, loc="upper left")
        return self._luu_hinh(fig, duong_dan_ra)

    def ve_xu_huong_tai_tao_theo_mua(
        self,
        bang_theo_nam_mua: pd.DataFrame,
        duong_dan_ra: str | Path,
    ) -> Path:
        """Ve bieu do duong xu huong ty trong dien tai tao theo mua qua cac nam.

        Tham so:
            bang_theo_nam_mua: Bang ket qua tu xu_huong_tai_tao_theo_mua_va_nam.
            duong_dan_ra: Duong dan tep PNG dau ra.

        Tra ve:
            Doi tuong Path tro toi tep bieu do PNG da luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot Year, Season hoac Renewable Share.
            LoiDinhDangDuLieu: Khi Year hoac Renewable Share toan gia tri thieu.
        """
        self._kiem_tra_bang(
            bang_theo_nam_mua,
            ["Year", "Season", "Renewable Share"],
            "Bang xu huong theo mua-nam",
        )

        df = bang_theo_nam_mua.copy()
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
        df["Renewable Share"] = pd.to_numeric(df["Renewable Share"], errors="coerce")
        df = df.dropna(subset=["Year", "Season", "Renewable Share"])
        if df.empty:
            raise LoiDinhDangDuLieu(
                "Khong co gia tri hop le de ve xu huong ty trong tai tao theo mua."
            )
        df["Year"] = df["Year"].astype(int)

        fig = Figure(figsize=self._kt_xu_huong)
        ax = fig.add_subplot(1, 1, 1)

        for mua in (m for m in self._thu_tu_mua if m in set(df["Season"])):
            nhom = df[df["Season"] == mua].sort_values("Year")
            ax.plot(
                nhom["Year"].to_numpy(dtype=int),
                nhom["Renewable Share"].to_numpy(dtype=float),
                marker=self._ky_hieu_mua.get(mua, "o"),
                linewidth=2.1,
                markersize=5.5,
                color=self._mau_mua.get(mua, "#333333"),
                label=mua,
            )

        nam_min, nam_max = int(df["Year"].min()), int(df["Year"].max())
        gia_tri_max = float(df["Renewable Share"].max())

        ax.set_title(
            f"Xu huong ty trong dien tai tao theo mua qua cac nam ({nam_min}-{nam_max})",
            fontsize=12.5,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Nam", fontsize=10.5)
        ax.set_ylabel("Ty trong dien tai tao (%)", fontsize=10.5)
        ax.set_ylim(0.0, min(max(gia_tri_max * 1.18, 10.0), 105.0))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(title="Seasons", loc="upper left", frameon=True, ncol=2)
        return self._luu_hinh(fig, duong_dan_ra)

    def ve_tat_ca(
        self,
        bang_theo_mua: pd.DataFrame,
        bang_theo_nam_mua: pd.DataFrame,
        thu_muc_ra: str | Path | None = None,
    ) -> list[Path]:
        """Ve du 2 bieu do phan tich mua va luu vao thu_muc_ra.

        Tham so:
            bang_theo_mua: Bang tong hop co cau nguon dien theo mua.
            bang_theo_nam_mua: Bang xu huong ty trong tai tao theo mua va nam.
            thu_muc_ra: Thu muc luu PNG; neu None doc duong_dan.phan_tich_mua.

        Tra ve:
            Danh sach Path tro toi 2 tep PNG da tao.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi du lieu toan gia tri thieu.
        """
        dich = self._thu_muc_mac_dinh if thu_muc_ra is None else Path(thu_muc_ra)
        dich.mkdir(parents=True, exist_ok=True)
        ds_tep = [
            self.ve_so_sanh_co_cau_theo_mua(bang_theo_mua, dich / self._ten_tep_so_sanh),
            self.ve_xu_huong_tai_tao_theo_mua(
                bang_theo_nam_mua, dich / self._ten_tep_xu_huong
            ),
        ]
        NHAT_KY.info("Da ve xong %d bieu do phan tich mua tai '%s'.", len(ds_tep), dich)
        return ds_tep


def ve_so_sanh_co_cau_theo_mua(
    bang_theo_mua: pd.DataFrame,
    duong_dan_ra: str | Path,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> Path:
    """Ham vo mong ve bieu do so sanh co cau nguon dien giua cac mua.

    Tham so:
        bang_theo_mua: Bang tong hop co cau nguon dien theo mua.
        duong_dan_ra: Duong dan tep PNG dau ra.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong Path tro toi tep PNG da tao.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh khong hop le.
    """
    return BieuDoPhanTichMua(config=config).ve_so_sanh_co_cau_theo_mua(
        bang_theo_mua, duong_dan_ra
    )


def ve_xu_huong_tai_tao_theo_mua(
    bang_theo_nam_mua: pd.DataFrame,
    duong_dan_ra: str | Path,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> Path:
    """Ham vo mong ve bieu do xu huong ty trong dien tai tao theo mua qua cac nam.

    Tham so:
        bang_theo_nam_mua: Bang xu huong theo mua va nam.
        duong_dan_ra: Duong dan tep PNG dau ra.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong Path tro toi tep PNG da tao.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh khong hop le.
    """
    return BieuDoPhanTichMua(config=config).ve_xu_huong_tai_tao_theo_mua(
        bang_theo_nam_mua, duong_dan_ra
    )


def ve_bieu_do_mua(
    bang_theo_mua: pd.DataFrame,
    bang_theo_nam_mua: pd.DataFrame,
    thu_muc_ra: str | Path | None = None,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> list[Path]:
    """Ham vo mong ve day du cac bieu do phan tich co cau nguon dien theo mua.

    Tham so:
        bang_theo_mua: Bang tong hop co cau nguon dien theo mua.
        bang_theo_nam_mua: Bang xu huong theo mua va nam.
        thu_muc_ra: Thu muc luu tep PNG; neu None doc tu cau_hinh.yaml.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Danh sach Path tro toi cac tep PNG da luu.

    Ngoai le:
        LoiDuLieuRong: Khi bang dau vao rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh khong hop le.
    """
    return BieuDoPhanTichMua(config=config).ve_tat_ca(
        bang_theo_mua, bang_theo_nam_mua, thu_muc_ra=thu_muc_ra
    )

#-------------------------------------------------------------------


class VeBieuDoNam:
    """Ve va xuat PNG cac bieu do xu huong co cau nguon dien theo nam.

    Tham so:
        thu_muc_ra: Thu muc luu tep PNG; neu None lay `<ket_qua>/phan_tich_nam`.
        cau_hinh: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong VeBieuDoNam.

    Ngoai le:
        LoiDinhDangDuLieu: Khi gia tri dpi hoac cau hinh khong hop le.
    """

    def __init__(
        self,
        thu_muc_ra: str | Path | None = None,
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo ve bieu do theo nam voi dpi va thu muc dich tu cau hinh.

        Tham so:
            thu_muc_ra: Thu muc xuat bieu do; neu None se doc tu cau_hinh.yaml.
            cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh hoac gia tri dpi khong hop le.
        """
        self._cau_hinh = self._doc_cau_hinh(cau_hinh)
        self._dpi = self._lay_dpi(self._cau_hinh)
        self._thu_muc_ra = self._xac_dinh_thu_muc(thu_muc_ra, self._cau_hinh)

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
    def _lay_dpi(cau_hinh: dict[str, Any]) -> int:
        """Doc do phan giai dpi (>= dpi_toi_thieu) tu bieu_do.dpi trong cau hinh."""
        bieu_do_cfg = cau_hinh.get("bieu_do", {})
        dpi_toi_thieu = 150
        dpi = 150
        if isinstance(bieu_do_cfg, dict):
            if "dpi_toi_thieu" in bieu_do_cfg:
                dpi_toi_thieu = bieu_do_cfg["dpi_toi_thieu"]
            if "dpi" in bieu_do_cfg:
                dpi = bieu_do_cfg["dpi"]
        if (
            isinstance(dpi_toi_thieu, bool)
            or not isinstance(dpi_toi_thieu, int)
            or dpi_toi_thieu <= 0
        ):
            raise LoiDinhDangDuLieu(
                "Gia tri 'bieu_do.dpi_toi_thieu' phai la so nguyen duong."
            )
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < dpi_toi_thieu:
            raise LoiDinhDangDuLieu(
                f"Gia tri 'bieu_do.dpi' phai la so nguyen >= {dpi_toi_thieu}."
            )
        return dpi

    @staticmethod
    def _xac_dinh_thu_muc(
        thu_muc_ra: str | Path | None,
        cau_hinh: dict[str, Any],
    ) -> Path:
        """Xac dinh thu muc luu bieu do dau ra."""
        if thu_muc_ra is not None:
            return Path(thu_muc_ra)
        duong_dan = cau_hinh.get("duong_dan", {})
        goc_kq = "ket_qua"
        if isinstance(duong_dan, dict) and duong_dan.get("ket_qua"):
            goc_kq = str(duong_dan["ket_qua"])
        return Path(goc_kq) / "phan_tich_nam"

    @property
    def dpi(self) -> int:
        """Tra ve do phan giai dpi dang dung de xuat anh PNG.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen la chi so dpi.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._dpi

    @property
    def thu_muc_ra(self) -> Path:
        """Tra ve thu muc luu cac tep PNG bieu do.

        Tham so:
            Khong co tham so.

        Tra ve:
            Doi tuong Path tro toi thu muc dau ra.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._thu_muc_ra

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta doi tuong VeBieuDoNam.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi thu muc luu anh va dpi.

        Ngoai le:
            Khong phat ngoai le.
        """
        return f"VeBieuDoNam(thu_muc_ra='{self._thu_muc_ra}', dpi={self._dpi})"

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai VeBieuDoNam theo thu muc xuat va dpi.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop, cung thu muc ra va cung dpi.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._thu_muc_ra == doi_tuong_khac._thu_muc_ra
            and self._dpi == doi_tuong_khac._dpi
        )

    @staticmethod
    def _kiem_tra_bang(df: pd.DataFrame, cot_bat_buoc: list[str], ten: str) -> None:
        """Kiem tra bang khong rong va co du cac cot can de ve bieu do."""
        if df is None or df.empty:
            raise LoiDuLieuRong(f"Bang du lieu '{ten}' bi rong, khong the ve bieu do.")
        thieu = [c for c in cot_bat_buoc if c not in df.columns]
        if thieu:
            raise LoiThieuCot(
                f"Bang '{ten}' thieu cot de ve bieu do: {', '.join(thieu)}."
            )

    def ve_xu_huong_4_nguon_chinh(
        self,
        bang_nam: pd.DataFrame,
        ten_tep: str = "h1_xu_huong_4_nguon_chinh.png",
    ) -> Path:
        """Ve bieu do duong ty trong thuy dien, gio, mat troi va hoa thach qua cac nam.

        Tham so:
            bang_nam: Bang thong ke theo nam tu PhanTichXuHuongNam.
            ten_tep: Ten tep PNG dau ra.

        Tra ve:
            Doi tuong Path tro toi tep PNG da luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang_nam rong.
            LoiThieuCot: Khi thieu cot can thiet.
        """
        cot_can = [
            "Year",
            "ty_trong_thuy_dien_khu_vuc_pct",
            "ty_trong_gio_khu_vuc_pct",
            "ty_trong_mat_troi_khu_vuc_pct",
            "ty_trong_hoa_thach_khu_vuc_pct",
        ]
        self._kiem_tra_bang(bang_nam, cot_can, "bang_nam")

        df = bang_nam.sort_values("Year")
        nam_min, nam_max = int(df["Year"].min()), int(df["Year"].max())

        self._thu_muc_ra.mkdir(parents=True, exist_ok=True)
        tep_ra = self._thu_muc_ra / ten_tep

        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(
            df["Year"],
            df["ty_trong_hoa_thach_khu_vuc_pct"],
            marker="o",
            linewidth=2.2,
            color="#d95f02",
            label="Hoa thach (Fossil)",
        )
        ax.plot(
            df["Year"],
            df["ty_trong_thuy_dien_khu_vuc_pct"],
            marker="s",
            linewidth=2.0,
            color="#1f78b4",
            label="Thuy dien (Hydro)",
        )
        ax.plot(
            df["Year"],
            df["ty_trong_gio_khu_vuc_pct"],
            marker="^",
            linewidth=2.0,
            color="#2ca02c",
            label="Dien gio (Wind)",
        )
        ax.plot(
            df["Year"],
            df["ty_trong_mat_troi_khu_vuc_pct"],
            marker="D",
            linewidth=2.0,
            color="#e6ab02",
            label="Dien mat troi (Solar)",
        )

        ax.set_title(
            f"Xu huong ty trong 4 nguon dien chinh o chau Au ({nam_min}-{nam_max})\n"
            "(Tinh theo tong san luong khu vuc; phan con lai la hat nhan & sinh khoi)",
            fontsize=11.5,
            pad=10,
        )
        ax.set_xlabel("Nam", fontsize=10)
        ax.set_ylabel("Ty trong (%)", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        fig.savefig(tep_ra, dpi=self._dpi)
        plt.close(fig)

        NHAT_KY.info("Da xuat bieu do 4 nguon chinh tai '%s'.", tep_ra)
        return tep_ra

    def ve_tai_tao_va_hoa_thach(
        self,
        bang_nam: pd.DataFrame,
        ten_tep: str = "h2_tai_tao_va_hoa_thach.png",
    ) -> Path:
        """Ve bieu do so sanh dien tai tao va hoa thach (khu vuc vs trung vi quoc gia).

        Tham so:
            bang_nam: Bang thong ke theo nam tu PhanTichXuHuongNam.
            ten_tep: Ten tep PNG dau ra.

        Tra ve:
            Doi tuong Path tro toi tep PNG da luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang_nam rong.
            LoiThieuCot: Khi thieu cot can thiet.
        """
        cot_can = [
            "Year",
            "ty_trong_tai_tao_khu_vuc_pct",
            "ty_trong_hoa_thach_khu_vuc_pct",
            "trung_vi_tai_tao_quoc_gia_pct",
        ]
        self._kiem_tra_bang(bang_nam, cot_can, "bang_nam")

        df = bang_nam.sort_values("Year")
        nam_min, nam_max = int(df["Year"].min()), int(df["Year"].max())

        self._thu_muc_ra.mkdir(parents=True, exist_ok=True)
        tep_ra = self._thu_muc_ra / ten_tep

        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(
            df["Year"],
            df["ty_trong_tai_tao_khu_vuc_pct"],
            marker="o",
            linewidth=2.3,
            color="#2b8cbe",
            label="Dien tai tao - Tong khu vuc (%)",
        )
        ax.plot(
            df["Year"],
            df["trung_vi_tai_tao_quoc_gia_pct"],
            linestyle="--",
            linewidth=1.8,
            color="#045a8d",
            label="Dien tai tao - Trung vi cap quoc gia (%)",
        )
        ax.plot(
            df["Year"],
            df["ty_trong_hoa_thach_khu_vuc_pct"],
            marker="s",
            linewidth=2.3,
            color="#d95f02",
            label="Dien hoa thach - Tong khu vuc (%)",
        )

        ax.set_title(
            f"Dich chuyen ty trong dien tai tao va hoa thach ({nam_min}-{nam_max})\n"
            "(Phan biet ty trong tong san luong khu vuc va trung vi cap quoc gia)",
            fontsize=11.5,
            pad=10,
        )
        ax.set_xlabel("Nam", fontsize=10)
        ax.set_ylabel("Ty trong (%)", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        fig.savefig(tep_ra, dpi=self._dpi)
        plt.close(fig)

        NHAT_KY.info("Da xuat bieu do tai tao vs hoa thach tai '%s'.", tep_ra)
        return tep_ra

    def ve_so_sanh_quoc_gia(
        self,
        bang_tieu_bieu: pd.DataFrame,
        ten_tep: str = "h3_so_sanh_quoc_gia_tieu_bieu.png",
    ) -> Path:
        """Ve bieu do cot ngang so sanh ty trong dien tai tao dau ky va cuoi ky.

        Tham so:
            bang_tieu_bieu: Bang quoc gia tieu bieu tu chon_quoc_gia_tieu_bieu.
            ten_tep: Ten tep PNG dau ra.

        Tra ve:
            Doi tuong Path tro toi tep PNG da luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang_tieu_bieu rong.
            LoiThieuCot: Khi thieu cot can thiet.
        """
        cot_can = [
            "country",
            "tai_tao_dau_pct",
            "tai_tao_cuoi_pct",
            "nam_dau",
            "nam_cuoi",
        ]
        self._kiem_tra_bang(bang_tieu_bieu, cot_can, "bang_tieu_bieu")

        df = bang_tieu_bieu.sort_values("tai_tao_cuoi_pct", ascending=True).reset_index(
            drop=True
        )
        moc_dau = int(df["nam_dau"].iloc[0])
        moc_cuoi = int(df["nam_cuoi"].iloc[0])

        self._thu_muc_ra.mkdir(parents=True, exist_ok=True)
        tep_ra = self._thu_muc_ra / ten_tep

        vi_tri = list(range(len(df)))
        do_rong = 0.36
        fig, ax = plt.subplots(figsize=(10, 5.8))

        ax.barh(
            [y - do_rong / 2 for y in vi_tri],
            df["tai_tao_dau_pct"],
            height=do_rong,
            color="#a6bddb",
            label=f"Nam {moc_dau} (%)",
        )
        ax.barh(
            [y + do_rong / 2 for y in vi_tri],
            df["tai_tao_cuoi_pct"],
            height=do_rong,
            color="#1b9e77",
            label=f"Nam {moc_cuoi} (%)",
        )

        ax.set_yticks(vi_tri)
        ax.set_yticklabels(df["country"])
        ax.set_xlim(0, 108)
        ax.set_xlabel("Ty trong dien tai tao (%)", fontsize=10)
        ax.set_ylabel("Quoc gia", fontsize=10)
        ax.set_title(
            f"So sanh ty trong dien tai tao cac quoc gia tieu bieu ({moc_dau} vs {moc_cuoi})",
            fontsize=11.5,
            pad=10,
        )
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()
        fig.savefig(tep_ra, dpi=self._dpi)
        plt.close(fig)

        NHAT_KY.info("Da xuat bieu do so sanh quoc gia tai '%s'.", tep_ra)
        return tep_ra

    def ve_tat_ca(
        self,
        bang_nam: pd.DataFrame,
        bang_tieu_bieu: pd.DataFrame,
    ) -> list[Path]:
        """Ve va luu du 3 bieu do xu huong theo nam vao thu muc dau ra.

        Tham so:
            bang_nam: Bang thong ke co cau theo nam.
            bang_tieu_bieu: Bang quoc gia tieu bieu dau ky - cuoi ky.

        Tra ve:
            Danh sach duong dan cac tep PNG da tao.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
        """
        return [
            self.ve_xu_huong_4_nguon_chinh(bang_nam),
            self.ve_tai_tao_va_hoa_thach(bang_nam),
            self.ve_so_sanh_quoc_gia(bang_tieu_bieu),
        ]

    def ve_tu_bang_tong_hop(self, df: pd.DataFrame) -> list[Path]:
        """Dieu phoi ve cac bieu do nam va nhom GDP (neu co) vao thu_muc_ra.

        Tham so:
            df: Bang du lieu cap quoc gia-nam da tinh ty trong (va gdp_tier neu co).

        Tra ve:
            Danh sach duong dan cac tep PNG da luu trong self._thu_muc_ra.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu rong hoac khong co dong hop le.
            LoiThieuCot: Khi thieu cot bat buoc de phan tich va ve bieu do.
            LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
        """
        if not isinstance(df, pd.DataFrame):
            raise LoiDinhDangDuLieu("Tham so 'df' phai la mot pandas DataFrame.")
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao de ve bieu do bi rong.")

        pt_nam = PhanTichXuHuongNam(df_nam=df, cau_hinh=self._cau_hinh)
        bang_nam = pt_nam.thong_ke_co_cau_theo_nam()
        bang_tieu_bieu = (
            pt_nam.chon_quoc_gia_tieu_bieu(pt_nam.so_sanh_quoc_gia())
            if bang_nam["Year"].nunique() >= 2
            else pd.DataFrame()
        )

        pt_gdp: PhanTichNhomGdp | None = None
        if "gdp_tier" in df.columns and df["gdp_tier"].dropna().any():
            pt_gdp = PhanTichNhomGdp(df_gdp=df, cau_hinh=self._cau_hinh)

        ds_hinh: list[Path] = [
            self.ve_xu_huong_4_nguon_chinh(bang_nam),
            self.ve_tai_tao_va_hoa_thach(bang_nam),
        ]
        if not bang_tieu_bieu.empty:
            ds_hinh.append(self.ve_so_sanh_quoc_gia(bang_tieu_bieu))

        if pt_gdp is not None:
            bang_trung_vi = pt_gdp.trung_vi_tai_tao_theo_nam()
            bo_ve_gdp = VeBieuDoGdp(
                thu_muc_ra=self._thu_muc_ra,
                cau_hinh=self._cau_hinh,
            )
            ds_hinh.extend(
                bo_ve_gdp.ve_tat_ca(
                    bang_trung_vi=bang_trung_vi,
                    bang_chenh_lech=pt_gdp.chenh_lech_q4_q1_theo_nam(),
                    bang_co_cau=pt_gdp.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False),
                    pham_vi_nam=None,
                )
            )

        return ds_hinh


def ve_bieu_do(df: pd.DataFrame, thu_muc_ra: str | Path) -> list[Path]:
    """Ham cong khai ve va xuat cac bieu do PNG vao thu_muc_ra.

    Tham so:
        df: Bang du lieu cap quoc gia-nam da tinh ty trong (va gdp_tier neu co).
        thu_muc_ra: Duong dan thu muc luu cac tep PNG dau ra.

    Tra ve:
        Danh sach duong dan cac tep PNG da luu trong thu_muc_ra.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc de ve bieu do.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    if thu_muc_ra is None or not str(thu_muc_ra).strip():
        raise LoiDinhDangDuLieu("Tham so 'thu_muc_ra' khong duoc rong hoac None.")
    bo_ve = VeBieuDoNam(thu_muc_ra=thu_muc_ra)
    return bo_ve.ve_tu_bang_tong_hop(df)