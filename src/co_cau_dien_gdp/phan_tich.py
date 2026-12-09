from pathlib import Path
from typing import Any
import sys

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT/"cau_hinh.yaml"

MUA_MAC_DINH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}

# ---------------------------------------------------------------------------
# Các hàm tiện ích nhỏ
# ---------------------------------------------------------------------------
def tai_cau_hinh(duong_dan: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Đọc tệp cấu hình YAML. Không có tệp thì trả về dict rỗng."""
    path = Path(duong_dan)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def tinh_tong(df: pd.DataFrame, cot: list[str]) -> pd.Series:
    """Cộng các cột theo từng dòng. Nếu tất cả đều thiếu (NaN) thì kết quả là NaN, không phải 0."""
    return df[cot].sum(axis=1, min_count=1)


def chia_phan_tram(tu_so: pd.Series, mau_so: pd.Series) -> pd.Series:
    """Tính tu_so / mau_so * 100. Mẫu số bằng 0 hoặc thiếu thì kết quả là NaN."""
    return tu_so / mau_so.where(mau_so != 0) * 100


# ---------------------------------------------------------------------------
# Lớp tong hop
# ---------------------------------------------------------------------------
class TongHopDienGdp:
    def __init__(
        self,
        df_monthly: pd.DataFrame,
        df_yearly: pd.DataFrame,
        df_world_bank: pd.DataFrame,
        config: dict[str, Any] | str | Path | None = None,
    ):
        self.df_monthly = df_monthly
        self.df_yearly = df_yearly
        self.df_world_bank = df_world_bank

        # config có thể là dict, đường dẫn, hoặc None (dùng đường dẫn mặc định)
        if isinstance(config, dict):
            self.config = config
        else:
            self.config = tai_cau_hinh(config or DEFAULT_CONFIG_PATH)

        cfg = self.config.get("phan_tich", {})
        self.nguon_tai_tao = list(
            cfg.get("nguon_tai_tao", ["hydro", "wind", "solar", "bioenergy", "other_renewables"])
        )
        self.nguon_hoa_thach = list(cfg.get("nguon_hoa_thach", ["coal", "gas", "other_fossil"]))
        self.nguon_chinh = list(cfg.get("nguon_chinh", ["hydro", "wind", "solar", "fossil"]))
        self.chuan_hoa_nguon = {
            str(k).strip().lower(): str(v).strip().lower()
            for k, v in cfg.get("chuan_hoa_nguon", {}).items()
        }
        # Quy ước mùa: {tháng: tên mùa}. Khóa trong YAML là chuỗi nên đổi sang int.
        self.quy_uoc_mua = {int(t): str(m) for t, m in cfg.get("mua", MUA_MAC_DINH).items()}
        # Số tháng mỗi mùa cần có, ví dụ {"Winter": 3, "Spring": 3, ...}
        self.so_thang_moi_mua = pd.Series(self.quy_uoc_mua).value_counts().to_dict()

    # -----------------------------------------------------------------------
    # Bước chuẩn bị dữ liệu tháng (dùng chung cho hàm theo năm và theo mùa)
    # -----------------------------------------------------------------------
    @staticmethod
    def _tim_cot(df: pd.DataFrame, ung_vien: list[str], mo_ta: str) -> str:
        """Trả về tên cột đầu tiên trong danh sách ứng viên có mặt trong df."""
        for col in ung_vien:
            if col in df.columns:
                return col
        raise KeyError(f"Thiếu cột {mo_ta}. Các tên hợp lệ: {ung_vien}")

    @staticmethod
    def _lay_cot_nguon(df: pd.DataFrame) -> list[str]:
        """Lấy các cột số là sản lượng điện (bỏ năm, tháng, tỷ trọng, cột phụ bắt đầu bằng '_')."""
        khong_phai_nguon = {"year", "month", "season", "value", "date", "ny.gdp.pcap.pp.kd"}
        cot_nguon = []
        for col in df.columns:
            ten = str(col).strip().lower()
            if ten.startswith("_") or ten in khong_phai_nguon or ten.endswith("share"):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                cot_nguon.append(col)
        return cot_nguon

    def _chuyen_sang_dang_rong(
        self, df: pd.DataFrame, col_country: str, col_iso3: str, col_date: str
    ) -> tuple[pd.DataFrame, list[str]]:
        """Đổi dữ liệu dạng dài (source, generation_twh) sang dạng rộng: mỗi nguồn một cột."""
        # Bỏ các dòng tổng hợp (nếu có) để không cộng trùng
        if "is_aggregated_source" in df.columns:
            la_tong_hop = df["is_aggregated_source"].astype(str).str.lower().isin(["true", "1", "yes"])
            df = df[~la_tong_hop]

        df = df.assign(
            _source=df["source"].astype("string").str.strip().str.lower().replace(self.chuan_hoa_nguon),
            generation_twh=pd.to_numeric(df["generation_twh"], errors="coerce"),
        )

        khoa = [col_country, col_iso3, col_date, "_year", "_month"]
        rong = df.groupby(khoa + ["_source"])["generation_twh"].sum(min_count=1).unstack("_source")
        rong.columns.name = None
        rong = rong.reset_index()

        cot_nguon = [c for c in rong.columns if c not in khoa]
        return rong, cot_nguon

    def _chuan_bi_df_thang(self, df: pd.DataFrame) -> tuple[pd.DataFrame, str, str, list[str]]:
        """Kiểm tra cột, chuẩn hóa kiểu dữ liệu, thêm cột _year, _month.
        Trả về (df, tên cột country, tên cột iso3, danh sách cột nguồn điện)."""
        if df is None or df.empty:
            raise ValueError("DataFrame đầu vào rỗng hoặc không hợp lệ.")

        col_country = self._tim_cot(df, ["Country", "country", "Area", "country_name"], "tên quốc gia")
        col_iso3 = self._tim_cot(df, ["ISO 3 code", "iso3", "countryiso3code", "Country Code"], "mã ISO3")
        col_date = self._tim_cot(df, ["Date", "date"], "ngày/tháng")

        out = df.copy()  # không sửa DataFrame gốc
        out[col_country] = out[col_country].astype("string").str.strip()
        out[col_iso3] = out[col_iso3].astype("string").str.strip().str.upper()
        out[col_date] = pd.to_datetime(out[col_date], errors="coerce")

        if out[col_date].isna().any():
            raise ValueError(f"Cột '{col_date}' chứa giá trị ngày tháng không hợp lệ.")

        out["_year"] = out[col_date].dt.year
        out["_month"] = out[col_date].dt.month

        if "source" in out.columns and "generation_twh" in out.columns:
            out, cot_nguon = self._chuyen_sang_dang_rong(out, col_country, col_iso3, col_date)
        else:
            cot_nguon = self._lay_cot_nguon(out)
            if not cot_nguon:
                raise ValueError("Không tìm thấy cột sản lượng điện hợp lệ trong dữ liệu tháng.")
            for c in cot_nguon:
                out[c] = pd.to_numeric(out[c], errors="coerce")

        # Mỗi (quốc gia, năm, tháng) chỉ được có một dòng, nếu không sẽ bị cộng đôi
        if out.duplicated(subset=[col_iso3, "_year", "_month"]).any():
            raise ValueError("Phát hiện bản ghi trùng khóa (ISO 3 code, Year, Month) trong dữ liệu tháng.")

        return out, col_country, col_iso3, cot_nguon

    # -----------------------------------------------------------------------
    # Hàm 1: tổng hợp theo năm
    # -----------------------------------------------------------------------
    def tong_hop_theo_nam(self, df_monthly: pd.DataFrame | None = None) -> pd.DataFrame:
        """Cộng sản lượng các tháng thành sản lượng cả năm cho từng quốc gia."""
        nguon = self.df_monthly if df_monthly is None else df_monthly
        df, col_country, col_iso3, cot_nguon = self._chuan_bi_df_thang(nguon)

        ket_qua = (
            df.groupby([col_country, col_iso3, "_year"], dropna=False)[cot_nguon]
            .sum(min_count=1)  # cả năm không có số liệu nào -> NaN, không phải 0
            .reset_index()
            .rename(columns={"_year": "Year"})
        )

        if ket_qua.duplicated(subset=[col_iso3, "Year"]).any():
            raise ValueError("Kết quả tổng hợp theo năm bị trùng khóa (ISO 3 code, Year).")

        return ket_qua.sort_values([col_iso3, "Year"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Hàm 2: tổng hợp theo mùa
    # -----------------------------------------------------------------------
    def tong_hop_theo_mua(self, df_monthly: pd.DataFrame | None = None) -> pd.DataFrame:
        """Cộng sản lượng theo mùa, kèm cột cho biết mùa đó có đủ số tháng hay không."""
        if not self.quy_uoc_mua:
            raise ValueError("Quy ước phân chia mùa ('phan_tich.mua') chưa được cấu hình.")

        nguon = self.df_monthly if df_monthly is None else df_monthly
        df, col_country, col_iso3, cot_nguon = self._chuan_bi_df_thang(nguon)

        thang_chua_dinh_nghia = sorted(set(df["_month"]) - set(self.quy_uoc_mua))
        if thang_chua_dinh_nghia:
            raise ValueError(f"Có tháng chưa được định nghĩa trong cấu hình mùa: {thang_chua_dinh_nghia}")

        df["Season"] = df["_month"].map(self.quy_uoc_mua)
        # Quy tắc gán năm: dùng năm dương lịch của tháng (tháng 12 thuộc Winter của chính năm đó)
        df["Year"] = df["_year"]

        nhom = df.groupby([col_country, col_iso3, "Year", "Season"], dropna=False)
        ket_qua = nhom[cot_nguon].sum(min_count=1)
        ket_qua["so_thang_co_du_lieu"] = nhom["_month"].nunique()
        ket_qua = ket_qua.reset_index()

        ket_qua["so_thang_ky_vong"] = ket_qua["Season"].map(self.so_thang_moi_mua)
        ket_qua["mua_day_du"] = ket_qua["so_thang_co_du_lieu"] >= ket_qua["so_thang_ky_vong"]

        if ket_qua.duplicated(subset=[col_iso3, "Year", "Season"]).any():
            raise ValueError("Kết quả tổng hợp theo mùa bị trùng khóa (ISO 3 code, Year, Season).")

        return ket_qua.sort_values([col_iso3, "Year", "Season"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Hàm 3: tính tỷ trọng các nguồn điện
    # -----------------------------------------------------------------------
    def _ten_chuan(self, ten_cot: str) -> str:
        """Đưa tên cột về tên nguồn chuẩn. Ví dụ 'Onshore Wind Generation' -> 'wind'."""
        ten = str(ten_cot).strip().lower()
        for hau_to in (" generation", "_generation", "_twh"):
            ten = ten.removesuffix(hau_to)
        return self.chuan_hoa_nguon.get(ten, ten)

    def _tim_cot_nguon(self, df: pd.DataFrame, danh_sach_nguon: list[str]) -> list[str]:
        """Tìm các cột của df thuộc danh sách nguồn (ví dụ danh sách nguồn tái tạo)."""
        can_tim = {str(n).strip().lower() for n in danh_sach_nguon}
        return [c for c in df.columns if self._ten_chuan(c) in can_tim]

    def tinh_ty_trong(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Thêm các cột: sản lượng tái tạo, hóa thạch, tổng, và các tỷ trọng (đơn vị %)."""
        base_df = self.df_yearly if df is None else df
        if base_df is None or base_df.empty:
            raise ValueError("DataFrame đầu vào cho tính tỷ trọng đang rỗng.")

        out = base_df.copy()

        cot_tai_tao = self._tim_cot_nguon(out, self.nguon_tai_tao)
        cot_hoa_thach = self._tim_cot_nguon(out, self.nguon_hoa_thach)
        if not cot_tai_tao and not cot_hoa_thach:
            raise ValueError("Không tìm thấy cột sản lượng thành phần thuộc nhóm tái tạo hoặc hóa thạch.")

        cot_thanh_phan = cot_tai_tao + cot_hoa_thach
        out[cot_thanh_phan] = out[cot_thanh_phan].apply(pd.to_numeric, errors="coerce")

        # Chỉ cộng từ các cột thành phần nên không bị cộng trùng với cột tổng hợp
        out["Renewable Generation"] = tinh_tong(out, cot_tai_tao)
        out["Fossil Generation"] = tinh_tong(out, cot_hoa_thach)
        out["Total Generation"] = tinh_tong(out, cot_thanh_phan)

        # Mọi tỷ trọng đều dùng chung một mẫu số: Total Generation
        tong = out["Total Generation"]
        out["Renewable Share"] = chia_phan_tram(out["Renewable Generation"], tong)
        out["Fossil Share"] = chia_phan_tram(out["Fossil Generation"], tong)

        # Tỷ trọng từng nguồn chính (hydro, wind, solar, ...); 'fossil' đã tính ở trên
        for nguon in self.nguon_chinh:
            if str(nguon).strip().lower() == "fossil":
                continue
            cot = self._tim_cot_nguon(out, [nguon])
            if cot:
                out[f"{str(nguon).capitalize()} Share"] = chia_phan_tram(tinh_tong(out, cot), tong)

        return out

    # -----------------------------------------------------------------------
    # Hàm 4: ghép GDP của World Bank
    # -----------------------------------------------------------------------
    @staticmethod
    def _them_khoa(df: pd.DataFrame, cot_iso: str, cot_nam: str, ten_nguon: str) -> pd.DataFrame:
        """Thêm hai cột khóa chuẩn hóa (_iso3, _nam) và kiểm tra khóa hợp lệ, không trùng."""
        df["_iso3"] = df[cot_iso].astype("string").str.strip().str.upper()
        df["_nam"] = pd.to_numeric(df[cot_nam], errors="coerce").astype("Int64")

        if df["_nam"].isna().any():
            raise ValueError(f"Cột năm trong dữ liệu {ten_nguon} có giá trị không hợp lệ.")
        if df.duplicated(subset=["_iso3", "_nam"]).any():
            raise ValueError(f"Khóa (ISO3, năm) trong dữ liệu {ten_nguon} bị trùng lặp.")
        return df

    def hop_nhat_gdp(
        self,
        df_ember: pd.DataFrame | None = None,
        df_world_bank: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Left join dữ liệu Ember với GDP bình quân đầu người PPP của World Bank."""
        ember = self.df_yearly if df_ember is None else df_ember
        wb = self.df_world_bank if df_world_bank is None else df_world_bank

        if ember is None or ember.empty:
            raise ValueError("DataFrame Ember đầu vào rỗng.")
        if wb is None or wb.empty:
            raise ValueError("DataFrame World Bank đầu vào rỗng.")

        ember, wb = ember.copy(), wb.copy()  # không sửa DataFrame gốc

        cot_iso_e = self._tim_cot(ember, ["ISO 3 code", "iso3"], "ISO3 của Ember")
        cot_nam_e = self._tim_cot(ember, ["Year", "year"], "Year của Ember")
        cot_iso_w = self._tim_cot(wb, ["countryiso3code", "ISO 3 code", "iso3", "Country Code"], "ISO3 của World Bank")
        cot_nam_w = self._tim_cot(wb, ["date", "Year", "year"], "năm của World Bank")
        cot_gdp = self._tim_cot(wb, ["NY.GDP.PCAP.PP.KD", "value", "gdp_per_capita_ppp_2021"], "GDP bình quân đầu người PPP")

        ember = self._them_khoa(ember, cot_iso_e, cot_nam_e, "Ember")
        wb = self._them_khoa(wb, cot_iso_w, cot_nam_w, "World Bank")
        wb["NY.GDP.PCAP.PP.KD"] = pd.to_numeric(wb[cot_gdp], errors="coerce")

        # Left join: giữ nguyên mọi dòng Ember, thiếu GDP thì để NaN (không điền, không xóa)
        ket_qua = ember.merge(
            wb[["_iso3", "_nam", "NY.GDP.PCAP.PP.KD"]],
            on=["_iso3", "_nam"],
            how="left",
            validate="one_to_one",
        )

        if len(ket_qua) != len(ember):
            raise ValueError(f"Số bản ghi thay đổi sau khi hợp nhất ({len(ember)} -> {len(ket_qua)}).")

        return ket_qua.drop(columns=["_iso3", "_nam"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Chạy toàn bộ quy trình
    # -----------------------------------------------------------------------
    def tong_hop(self, tu_du_lieu_thang: bool = True) -> pd.DataFrame:
        """Chạy lần lượt: tổng hợp theo năm -> tính tỷ trọng -> ghép GDP.

        tu_du_lieu_thang=True : tổng hợp từ df_monthly lên năm (bước 1 chạy).
        tu_du_lieu_thang=False: dùng luôn df_yearly đã có sẵn (bỏ qua bước 1).
        Trả về df_merged.
        """
        if tu_du_lieu_thang:
            df_nam = self.tong_hop_theo_nam()
        else:
            df_nam = self.df_yearly

        df_chi_tieu = self.tinh_ty_trong(df_nam)
        return self.hop_nhat_gdp(df_chi_tieu)