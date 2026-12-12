"""Ve cac bieu do phan tich xu huong co cau nguon dien theo nam (2000-2025)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .cau_hinh import QuanLyCauHinh  # noqa: E402
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot  # noqa: E402
from .phan_tich import tai_cau_hinh  # noqa: E402

NHAT_KY = logging.getLogger(__name__)
DUONG_DAN_CAU_HINH_MAC_DINH = Path("cau_hinh.yaml")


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
        """Doc do phan giai dpi (>= 150) tu bieu_do.dpi trong cau hinh."""
        bieu_do_cfg = cau_hinh.get("bieu_do", {})
        dpi = 150
        if isinstance(bieu_do_cfg, dict) and "dpi" in bieu_do_cfg:
            dpi = bieu_do_cfg["dpi"]
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
            raise LoiDinhDangDuLieu("Gia tri 'bieu_do.dpi' phai la so nguyen duong.")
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


def ve_bieu_do_nam(
    bang_nam: pd.DataFrame,
    bang_tieu_bieu: pd.DataFrame,
    thu_muc_ra: str | Path | None = None,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> list[Path]:
    """Ham vo mong ve tron bo bieu do xu huong theo nam.

    Tham so:
        bang_nam: Bang thong ke co cau theo nam.
        bang_tieu_bieu: Bang cac quoc gia tieu bieu dau ky - cuoi ky.
        thu_muc_ra: Thu muc luu tep PNG; neu None lay tu cau_hinh.yaml.
        cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

    Tra ve:
        Danh sach duong dan cac tep PNG da xuat.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi gia tri dpi hoac cau hinh khong hop le.
    """
    bo_ve = VeBieuDoNam(thu_muc_ra=thu_muc_ra, cau_hinh=cau_hinh)
    return bo_ve.ve_tat_ca(bang_nam=bang_nam, bang_tieu_bieu=bang_tieu_bieu)
