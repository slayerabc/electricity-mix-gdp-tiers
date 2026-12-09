"""Kiểm thử cho src/co_cau_dien_gdp/phan_tich.py (lớp TongHopDienGdp).

Chạy từ thư mục gốc dự án:
    pytest tests/test_phan_tich.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pandas.testing import assert_frame_equal

# Tự thêm thư mục src vào sys.path để import được co_cau_dien_gdp
THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_SRC = THU_MUC_GOC / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from co_cau_dien_gdp.phan_tich import (  # noqa: E402
    TongHopDienGdp,
    chia_phan_tram,
    tai_cau_hinh,
    tinh_tong,
)

# ---------------------------------------------------------------------------
# Cấu hình và dữ liệu dùng chung
# ---------------------------------------------------------------------------
CAU_HINH = {
    "phan_tich": {
        "nguon_tai_tao": ["hydro", "wind", "solar", "bioenergy", "other_renewables"],
        "nguon_hoa_thach": ["coal", "gas", "other_fossil"],
        "nguon_chinh": ["hydro", "wind", "solar", "fossil"],
        "chuan_hoa_nguon": {
            "onshore wind": "wind",
            "offshore wind": "wind",
            "lignite": "coal",
            "hard coal": "coal",
            "other renewables": "other_renewables",
            "other fossil": "other_fossil",
        },
        "mua": {
            "12": "Winter", "1": "Winter", "2": "Winter",
            "3": "Spring", "4": "Spring", "5": "Spring",
            "6": "Summer", "7": "Summer", "8": "Summer",
            "9": "Autumn", "10": "Autumn", "11": "Autumn",
        },
    }
}


def tao_pt(df_monthly=None, df_yearly=None, df_world_bank=None, config=None):
    return TongHopDienGdp(df_monthly, df_yearly, df_world_bank, config=config or CAU_HINH)


def tao_df_thang(iso="VNM", ten="Vietnam", nam=2020, thang=range(1, 13), **nguon):
    """Dữ liệu tháng dạng rộng. Mỗi nguồn là một số (lặp mọi tháng) hoặc một list theo tháng."""
    thang = list(thang)
    du_lieu = {
        "Country": ten,
        "ISO 3 code": iso,
        "Date": [f"{nam}-{m:02d}-01" for m in thang],
    }
    for ten_cot, gia_tri in nguon.items():
        du_lieu[ten_cot.replace("_", " ")] = gia_tri
    return pd.DataFrame(du_lieu)


def tao_df_dai(thang=range(1, 13)):
    """Dữ liệu tháng dạng dài (giống file Ember): mỗi dòng là một nguồn."""
    dong = []
    for m in thang:
        ngay = f"2020-{m:02d}-01"
        for nguon, gia_tri, la_tong in [
            ("Hydro", 1.0, False),
            ("Onshore wind", 0.5, False),
            ("Offshore wind", 0.5, False),
            ("Coal", 2.0, False),
            ("Fossil", 99.0, True),  # dòng tổng hợp, phải bị loại
        ]:
            dong.append(("Vietnam", "vnm", ngay, nguon, la_tong, gia_tri))
    return pd.DataFrame(
        dong,
        columns=["country", "iso3", "date", "source", "is_aggregated_source", "generation_twh"],
    )


def lay(df, cot_iso, iso, cot, **dieu_kien):
    """Lấy một giá trị đơn lẻ từ df theo ISO3 (và các điều kiện thêm, ví dụ Year=2020)."""
    mask = df[cot_iso] == iso
    for k, v in dieu_kien.items():
        mask &= df[k] == v
    ket_qua = df.loc[mask, cot]
    assert len(ket_qua) == 1, f"Mong đợi đúng 1 dòng, nhận {len(ket_qua)}"
    return ket_qua.iloc[0]


# ===========================================================================
# Hàm tiện ích và cấu hình
# ===========================================================================
class TestTienIch:
    def test_tinh_tong_bo_qua_nan_nhung_giu_nan_neu_thieu_het(self):
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [2.0, 3.0, np.nan]})
        ket_qua = tinh_tong(df, ["a", "b"])
        assert ket_qua.iloc[0] == 3.0
        assert ket_qua.iloc[1] == 3.0
        assert np.isnan(ket_qua.iloc[2])  # toàn bộ thiếu -> NaN, không phải 0

    def test_chia_phan_tram_xu_ly_mau_so_khong_va_thieu(self):
        tu = pd.Series([1.0, 1.0, np.nan, 0.0])
        mau = pd.Series([4.0, 0.0, 4.0, 4.0])
        ket_qua = chia_phan_tram(tu, mau)
        assert ket_qua.iloc[0] == 25.0
        assert np.isnan(ket_qua.iloc[1])  # mẫu số 0
        assert np.isnan(ket_qua.iloc[2])  # tử số thiếu
        assert ket_qua.iloc[3] == 0.0

    def test_tai_cau_hinh_khong_co_tep_tra_ve_dict_rong(self, tmp_path):
        assert tai_cau_hinh(tmp_path / "khong_ton_tai.yaml") == {}

    def test_tai_cau_hinh_doc_tep_yaml_va_khoi_tao_tu_duong_dan(self, tmp_path):
        tep = tmp_path / "cfg.yaml"
        tep.write_text(yaml.safe_dump(CAU_HINH), encoding="utf-8")
        pt = TongHopDienGdp(None, None, None, config=tep)
        assert pt.quy_uoc_mua[12] == "Winter"  # khóa chuỗi "12" được đổi sang int
        assert pt.chuan_hoa_nguon["onshore wind"] == "wind"

    def test_khoi_tao_voi_config_rong_dung_gia_tri_mac_dinh(self):
        pt = TongHopDienGdp(None, None, None, config={})
        assert pt.quy_uoc_mua[7] == "Summer"
        assert pt.so_thang_moi_mua == {"Winter": 3, "Spring": 3, "Summer": 3, "Autumn": 3}
        assert "hydro" in pt.nguon_tai_tao


# ===========================================================================
# Hàm 1: tong_hop_theo_nam
# ===========================================================================
class TestTongHopTheoNam:
    def test_du_lieu_binh_thuong(self):
        vn = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Wind=2.0, Coal=3.0)
        vn_2021 = tao_df_thang("VNM", "Vietnam", 2021, thang=range(1, 7), Hydro=1.0, Wind=0.0, Coal=1.0)
        lao = tao_df_thang("LAO", "Laos", 2020, Hydro=0.5, Wind=0.0, Coal=0.0)
        df = pd.concat([vn, vn_2021, lao], ignore_index=True)

        kq = tao_pt(df).tong_hop_theo_nam()

        assert len(kq) == 3  # 3 cặp (quốc gia, năm)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2020) == pytest.approx(12.0)
        assert lay(kq, "ISO 3 code", "VNM", "Wind", Year=2020) == pytest.approx(24.0)
        assert lay(kq, "ISO 3 code", "VNM", "Coal", Year=2020) == pytest.approx(36.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2021) == pytest.approx(6.0)
        assert lay(kq, "ISO 3 code", "LAO", "Hydro", Year=2020) == pytest.approx(6.0)

    def test_giu_dung_thong_tin_quoc_gia_va_nam(self):
        df = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "Country"] == "Vietnam"
        assert kq.loc[0, "ISO 3 code"] == "VNM"
        assert kq.loc[0, "Year"] == 2020

    def test_khong_tao_cot_phu_va_khong_cong_nham_nam_thang(self):
        df = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Wind=2.0)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert set(kq.columns) == {"Country", "ISO 3 code", "Year", "Hydro", "Wind"}

    def test_khong_lam_thay_doi_dataframe_dau_vao(self):
        df = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Wind=2.0)
        ban_sao = df.copy(deep=True)
        tao_pt(df).tong_hop_theo_nam()
        assert_frame_equal(df, ban_sao)

    def test_chuan_hoa_khoang_trang_va_chu_hoa_iso3(self):
        df = tao_df_thang(" vnm ", "  Vietnam ", 2020, Hydro=1.0)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "ISO 3 code"] == "VNM"
        assert kq.loc[0, "Country"] == "Vietnam"

    def test_dang_dai_gop_nguon_va_bo_dong_tong_hop(self):
        kq = tao_pt(tao_df_dai()).tong_hop_theo_nam()
        assert len(kq) == 1
        assert kq.loc[0, "iso3"] == "VNM"
        assert kq.loc[0, "hydro"] == pytest.approx(12.0)
        assert kq.loc[0, "wind"] == pytest.approx(12.0)  # onshore 6 + offshore 6
        assert kq.loc[0, "coal"] == pytest.approx(24.0)
        assert "fossil" not in kq.columns  # dòng tổng hợp đã bị loại

    # --- dữ liệu thiếu ---
    def test_thieu_mot_vai_thang_van_cong_cac_thang_con_lai(self):
        hydro = [1.0] * 12
        hydro[0] = hydro[1] = np.nan
        kq = tao_pt(tao_df_thang(Hydro=hydro)).tong_hop_theo_nam()
        assert kq.loc[0, "Hydro"] == pytest.approx(10.0)

    def test_thieu_ca_nam_ra_nan_khong_phai_khong(self):
        df = tao_df_thang(Hydro=1.0, Wind=np.nan)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "Hydro"] == pytest.approx(12.0)
        assert np.isnan(kq.loc[0, "Wind"])

    def test_gia_tri_chu_duoc_coi_la_thieu(self):
        # Dạng dài: generation_twh được ép sang số, giá trị chữ thành NaN
        df = tao_df_dai()
        df["generation_twh"] = df["generation_twh"].astype(object)
        df.loc[(df["source"] == "Hydro") & (df["date"] == "2020-01-01"), "generation_twh"] = "abc"
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "hydro"] == pytest.approx(11.0)

    # --- dữ liệu không hợp lệ ---
    def test_ngay_khong_hop_le(self):
        df = tao_df_thang(thang=[1, 2], Hydro=1.0)
        df.loc[1, "Date"] = "khong-phai-ngay"
        with pytest.raises(ValueError, match="ngày tháng không hợp lệ"):
            tao_pt(df).tong_hop_theo_nam()

    def test_trung_khoa_quoc_gia_nam_thang(self):
        df = tao_df_thang(thang=[1, 1], Hydro=1.0)
        with pytest.raises(ValueError, match="trùng khóa"):
            tao_pt(df).tong_hop_theo_nam()

    def test_thieu_cot_ngay(self):
        df = tao_df_thang(Hydro=1.0).drop(columns=["Date"])
        with pytest.raises(KeyError, match="ngày"):
            tao_pt(df).tong_hop_theo_nam()

    def test_thieu_cot_iso3(self):
        df = tao_df_thang(Hydro=1.0).drop(columns=["ISO 3 code"])
        with pytest.raises(KeyError, match="ISO3"):
            tao_pt(df).tong_hop_theo_nam()

    def test_khong_co_cot_san_luong(self):
        df = tao_df_thang().loc[:, ["Country", "ISO 3 code", "Date"]]
        with pytest.raises(ValueError, match="sản lượng"):
            tao_pt(df).tong_hop_theo_nam()

    @pytest.mark.parametrize("df_rong", [None, pd.DataFrame()])
    def test_dataframe_rong(self, df_rong):
        with pytest.raises(ValueError, match="rỗng"):
            tao_pt(df_rong).tong_hop_theo_nam()

    def test_truyen_df_truc_tiep_thay_vi_dung_df_luc_khoi_tao(self):
        pt = tao_pt(df_monthly=None)
        kq = pt.tong_hop_theo_nam(tao_df_thang(Hydro=1.0))
        assert kq.loc[0, "Hydro"] == pytest.approx(12.0)


# ===========================================================================
# Hàm 2: tong_hop_theo_mua
# ===========================================================================
class TestTongHopTheoMua:
    @pytest.mark.parametrize(
        "thang, mua",
        [
            (1, "Winter"), (2, "Winter"), (12, "Winter"),   # đầu năm / cuối năm
            (3, "Spring"), (5, "Spring"),
            (6, "Summer"), (8, "Summer"),
            (9, "Autumn"), (11, "Autumn"),
        ],
    )
    def test_phan_loai_thang_vao_dung_mua(self, thang, mua):
        df = tao_df_thang(thang=[thang], Hydro=1.0)
        kq = tao_pt(df).tong_hop_theo_mua()
        assert kq.loc[0, "Season"] == mua

    def test_tong_hop_dung_san_luong_moi_mua(self):
        # Hydro = số tháng: 1, 2, ..., 12
        df = tao_df_thang(Hydro=[float(m) for m in range(1, 13)])
        kq = tao_pt(df).tong_hop_theo_mua()

        assert len(kq) == 4
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Winter") == pytest.approx(1 + 2 + 12)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Spring") == pytest.approx(3 + 4 + 5)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Summer") == pytest.approx(6 + 7 + 8)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Autumn") == pytest.approx(9 + 10 + 11)

    def test_du_12_thang_moi_mua_deu_day_du(self):
        kq = tao_pt(tao_df_thang(Hydro=1.0)).tong_hop_theo_mua()
        assert kq["mua_day_du"].all()
        assert (kq["so_thang_co_du_lieu"] == 3).all()
        assert (kq["so_thang_ky_vong"] == 3).all()

    def test_thieu_thang_danh_dau_mua_chua_day_du(self):
        df = tao_df_thang(thang=[m for m in range(1, 13) if m != 2], Hydro=1.0)  # thiếu tháng 2
        kq = tao_pt(df).tong_hop_theo_mua()

        winter = kq[kq["Season"] == "Winter"].iloc[0]
        assert winter["so_thang_co_du_lieu"] == 2
        assert not winter["mua_day_du"]
        assert winter["Hydro"] == pytest.approx(2.0)

        cac_mua_khac = kq[kq["Season"] != "Winter"]
        assert cac_mua_khac["mua_day_du"].all()

    def test_chi_co_thang_dau_nam_va_cuoi_nam(self):
        """Quy tắc hiện tại: tháng 12 thuộc Winter của chính năm dương lịch đó."""
        df = pd.concat(
            [
                tao_df_thang(nam=2020, thang=[12], Hydro=5.0),
                tao_df_thang(nam=2021, thang=[1], Hydro=7.0),
            ],
            ignore_index=True,
        )
        kq = tao_pt(df).tong_hop_theo_mua()

        assert len(kq) == 2
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2020, Season="Winter") == pytest.approx(5.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2021, Season="Winter") == pytest.approx(7.0)
        assert not kq["mua_day_du"].any()  # mỗi mùa chỉ có 1/3 tháng

    def test_khong_trung_khoa_iso3_nam_mua(self):
        df = pd.concat(
            [tao_df_thang("VNM", nam=2020, Hydro=1.0), tao_df_thang("LAO", "Laos", nam=2021, Hydro=1.0)],
            ignore_index=True,
        )
        kq = tao_pt(df).tong_hop_theo_mua()
        assert not kq.duplicated(subset=["ISO 3 code", "Year", "Season"]).any()
        assert len(kq) == 8

    def test_thieu_gia_tri_nhung_thang_van_duoc_dem(self):
        # Tháng 1 có dòng nhưng Hydro thiếu -> vẫn tính là có 3 tháng quan sát
        hydro = [np.nan] + [1.0] * 11
        kq = tao_pt(tao_df_thang(Hydro=hydro)).tong_hop_theo_mua()
        winter = kq[kq["Season"] == "Winter"].iloc[0]
        assert winter["Hydro"] == pytest.approx(2.0)
        assert winter["so_thang_co_du_lieu"] == 3

    def test_khong_lam_thay_doi_dataframe_dau_vao(self):
        df = tao_df_thang(Hydro=1.0)
        ban_sao = df.copy(deep=True)
        tao_pt(df).tong_hop_theo_mua()
        assert_frame_equal(df, ban_sao)

    def test_thang_chua_duoc_dinh_nghia_trong_cau_hinh(self):
        cfg = {"phan_tich": {**CAU_HINH["phan_tich"], "mua": {"1": "Winter", "2": "Winter"}}}
        with pytest.raises(ValueError, match="chưa được định nghĩa"):
            tao_pt(tao_df_thang(Hydro=1.0), config=cfg).tong_hop_theo_mua()

    def test_cau_hinh_mua_rong(self):
        pt = tao_pt(tao_df_thang(Hydro=1.0))
        pt.quy_uoc_mua = {}
        with pytest.raises(ValueError, match="chưa được cấu hình"):
            pt.tong_hop_theo_mua()

    def test_trung_khoa_thang(self):
        df = tao_df_thang(thang=[1, 1], Hydro=1.0)
        with pytest.raises(ValueError, match="trùng khóa"):
            tao_pt(df).tong_hop_theo_mua()


# ===========================================================================
# Hàm 3: tinh_ty_trong
# ===========================================================================
def tao_df_nam(**cot):
    """Bảng năm cho 1 dòng mỗi quốc gia. Mỗi cột là list cùng độ dài."""
    n = len(next(iter(cot.values())))
    du_lieu = {"ISO 3 code": [f"C{i}" for i in range(n)], "Year": [2020] * n}
    du_lieu.update({k.replace("_", " "): v for k, v in cot.items()})
    return pd.DataFrame(du_lieu)


class TestTinhTyTrong:
    def test_tinh_dung_san_luong_va_ty_trong(self):
        df = tao_df_nam(hydro=[20.0], wind=[10.0], solar=[10.0], coal=[50.0], gas=[10.0])
        kq = tao_pt().tinh_ty_trong(df)

        assert kq.loc[0, "Renewable Generation"] == pytest.approx(40.0)
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(60.0)
        assert kq.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(40.0)
        assert kq.loc[0, "Fossil Share"] == pytest.approx(60.0)
        assert kq.loc[0, "Hydro Share"] == pytest.approx(20.0)
        assert kq.loc[0, "Wind Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Solar Share"] == pytest.approx(10.0)

    # --- kiểm thử từng nhóm nguồn điện ---
    @pytest.mark.parametrize(
        "cot, ten_chia_se",
        [("hydro", "Hydro Share"), ("wind", "Wind Share"), ("solar", "Solar Share")],
    )
    def test_ty_trong_tung_nguon_chinh(self, cot, ten_chia_se):
        du_lieu = {"hydro": [0.0], "wind": [0.0], "solar": [0.0], "coal": [60.0]}
        du_lieu[cot] = [40.0]
        kq = tao_pt().tinh_ty_trong(tao_df_nam(**du_lieu))
        assert kq.loc[0, ten_chia_se] == pytest.approx(40.0)

    @pytest.mark.parametrize("cot", ["hydro", "wind", "solar", "bioenergy", "other_renewables"])
    def test_moi_nguon_tai_tao_duoc_tinh_vao_nhom_tai_tao(self, cot):
        kq = tao_pt().tinh_ty_trong(tao_df_nam(**{cot: [30.0], "coal": [70.0]}))
        assert kq.loc[0, "Renewable Generation"] == pytest.approx(30.0)
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(70.0)

    @pytest.mark.parametrize("cot", ["coal", "gas", "other_fossil"])
    def test_moi_nguon_hoa_thach_duoc_tinh_vao_nhom_hoa_thach(self, cot):
        kq = tao_pt().tinh_ty_trong(tao_df_nam(**{cot: [70.0], "hydro": [30.0]}))
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(70.0)
        assert kq.loc[0, "Fossil Share"] == pytest.approx(70.0)

    def test_nguon_khong_thuoc_hai_nhom_khong_vao_tong(self):
        # nuclear không thuộc tái tạo hay hóa thạch nên không nằm trong mẫu số
        df = tao_df_nam(hydro=[10.0], coal=[10.0], nuclear=[100.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(20.0)

    def test_ten_cot_goc_duoc_chuan_hoa_theo_cau_hinh(self):
        df = tao_df_nam(Onshore_wind=[5.0], Offshore_wind=[5.0], hydro=[90.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Wind Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(100.0)

    def test_chap_nhan_hau_to_generation(self):
        df = tao_df_nam(**{"Hydro_Generation": [30.0], "Coal_Generation": [70.0]})
        df = df.rename(columns={"Hydro Generation": "Hydro Generation", "Coal Generation": "Coal Generation"})
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(30.0)

    # --- không cộng trùng ---
    def test_khong_cong_trung_cot_tong_hop_co_san(self):
        df = tao_df_nam(hydro=[20.0], wind=[10.0], coal=[70.0])
        df["Renewable Generation"] = 999.0
        df["Renewables Generation"] = 999.0
        df["Fossil Generation"] = 999.0
        df["Total Generation"] = 999.0
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq.loc[0, "Renewable Generation"] == pytest.approx(30.0)
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(70.0)

    def test_cac_ty_trong_dung_chung_mau_so_va_cong_lai_bang_100(self):
        df = tao_df_nam(
            hydro=[10.0, 1.0], wind=[5.0, 2.0], solar=[5.0, 3.0],
            coal=[40.0, 4.0], gas=[40.0, 0.0],
        )
        kq = tao_pt().tinh_ty_trong(df)
        assert (kq["Renewable Share"] + kq["Fossil Share"]).tolist() == pytest.approx([100.0, 100.0])
        tong_ba_nguon = kq["Hydro Share"] + kq["Wind Share"] + kq["Solar Share"]
        assert tong_ba_nguon.tolist() == pytest.approx(kq["Renewable Share"].tolist())

    def test_ty_trong_nam_trong_khoang_0_den_100(self):
        df = tao_df_nam(
            hydro=[0.0, 50.0, 100.0], wind=[0.0, 25.0, 0.0],
            solar=[0.0, 0.0, 0.0], coal=[10.0, 25.0, 0.0],
        )
        kq = tao_pt().tinh_ty_trong(df)
        cot_share = [c for c in kq.columns if c.endswith("Share")]
        assert cot_share
        for c in cot_share:
            gia_tri = kq[c].dropna()
            assert ((gia_tri >= 0) & (gia_tri <= 100)).all(), c

    # --- tổng bằng 0 và dữ liệu thiếu ---
    def test_tong_bang_khong_cho_ty_trong_nan(self):
        df = tao_df_nam(hydro=[0.0], wind=[0.0], coal=[0.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == 0.0
        for c in ["Renewable Share", "Fossil Share", "Hydro Share", "Wind Share"]:
            assert np.isnan(kq.loc[0, c]), c
        assert not np.isinf(kq.select_dtypes("number").to_numpy()).any()

    def test_thieu_toan_bo_du_lieu_cho_nan(self):
        df = tao_df_nam(hydro=[np.nan], wind=[np.nan], coal=[np.nan])
        kq = tao_pt().tinh_ty_trong(df)
        assert np.isnan(kq.loc[0, "Total Generation"])
        assert np.isnan(kq.loc[0, "Renewable Share"])

    def test_thieu_mot_phan_van_tinh_tren_nguon_con_lai(self):
        df = tao_df_nam(hydro=[np.nan], wind=[10.0], coal=[30.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(40.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(25.0)
        assert np.isnan(kq.loc[0, "Hydro Share"])  # nguồn hydro thiếu -> tỷ trọng thiếu

    def test_chi_co_nhom_tai_tao_thi_hoa_thach_la_nan(self):
        kq = tao_pt().tinh_ty_trong(tao_df_nam(hydro=[10.0], wind=[10.0]))
        assert kq.loc[0, "Renewable Share"] == pytest.approx(100.0)
        assert np.isnan(kq.loc[0, "Fossil Generation"])
        assert np.isnan(kq.loc[0, "Fossil Share"])

    def test_gia_tri_dang_chu_duoc_ep_thanh_nan(self):
        df = tao_df_nam(hydro=["abc"], wind=[10.0], coal=[10.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(20.0)

    # --- giữ nguyên dữ liệu gốc ---
    def test_giu_cac_cot_goc_va_khong_sua_dau_vao(self):
        df = tao_df_nam(hydro=[20.0], coal=[80.0])
        ban_sao = df.copy(deep=True)
        kq = tao_pt().tinh_ty_trong(df)
        assert_frame_equal(df, ban_sao)
        assert_frame_equal(kq[df.columns], df)  # các cột gốc giữ nguyên giá trị

    def test_dung_df_yearly_khi_khong_truyen_tham_so(self):
        df = tao_df_nam(hydro=[20.0], coal=[80.0])
        kq = tao_pt(df_yearly=df).tinh_ty_trong()
        assert kq.loc[0, "Renewable Share"] == pytest.approx(20.0)

    # --- lỗi ---
    def test_thieu_cot_san_luong_thanh_phan(self):
        df = pd.DataFrame({"ISO 3 code": ["VNM"], "Year": [2020], "foo": [1.0]})
        with pytest.raises(ValueError, match="Không tìm thấy cột sản lượng thành phần"):
            tao_pt().tinh_ty_trong(df)

    @pytest.mark.parametrize("df_rong", [None, pd.DataFrame()])
    def test_dataframe_rong(self, df_rong):
        with pytest.raises(ValueError, match="rỗng"):
            tao_pt().tinh_ty_trong(df_rong)


# ===========================================================================
# Hàm 4: hop_nhat_gdp
# ===========================================================================
@pytest.fixture
def ember():
    return pd.DataFrame(
        {
            "ISO 3 code": ["VNM", "VNM", "LAO", "KHM"],
            "Year": [2019, 2020, 2020, 2020],
            "Total Generation": [100.0, 110.0, 20.0, 30.0],
            "Renewable Share": [40.0, 45.0, 90.0, 10.0],
        }
    )


@pytest.fixture
def world_bank():
    return pd.DataFrame(
        {
            "countryiso3code": ["VNM", "VNM", "LAO", "THA"],
            "date": ["2019", "2020", "2020", "2020"],
            "NY.GDP.PCAP.PP.KD": [10.0, 11.0, 5.0, 99.0],
        }
    )


class TestHopNhatGdp:
    def test_ghep_dung_gdp_theo_quoc_gia_va_nam(self, ember, world_bank):
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2019) == 10.0
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2020) == 11.0
        assert lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020) == 5.0

    def test_giu_nguyen_so_dong_va_cac_cot_ember(self, ember, world_bank):
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert len(kq) == len(ember)
        assert_frame_equal(kq[ember.columns], ember)

    def test_khong_de_lai_cot_khoa_phu(self, ember, world_bank):
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert set(kq.columns) == set(ember.columns) | {"NY.GDP.PCAP.PP.KD"}

    def test_khoa_khong_khop_giu_quan_sat_ember_va_gdp_la_nan(self, ember, world_bank):
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        # KHM có trong Ember nhưng không có trong World Bank
        assert len(kq[kq["ISO 3 code"] == "KHM"]) == 1
        assert np.isnan(lay(kq, "ISO 3 code", "KHM", "NY.GDP.PCAP.PP.KD", Year=2020))
        # THA chỉ có trong World Bank nên không được xuất hiện
        assert "THA" not in set(kq["ISO 3 code"])

    def test_nam_khong_khop_cho_cung_quoc_gia(self, ember, world_bank):
        world_bank.loc[world_bank["countryiso3code"] == "LAO", "date"] = "2018"
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert np.isnan(lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))
        assert len(kq) == len(ember)

    def test_gdp_thieu_giu_nan_va_khong_dien(self, ember, world_bank):
        world_bank.loc[world_bank["countryiso3code"] == "LAO", "NY.GDP.PCAP.PP.KD"] = None
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert np.isnan(lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2020) == 11.0  # dòng khác không đổi

    def test_gdp_dang_chu_duoc_ep_thanh_nan(self, ember, world_bank):
        world_bank["NY.GDP.PCAP.PP.KD"] = world_bank["NY.GDP.PCAP.PP.KD"].astype(object)
        world_bank.loc[world_bank["countryiso3code"] == "LAO", "NY.GDP.PCAP.PP.KD"] = "n/a"
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert np.isnan(lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))

    def test_chuan_hoa_iso3_va_kieu_nam(self, ember, world_bank):
        ember["ISO 3 code"] = [" vnm", "VNM ", "lao", "khm"]
        world_bank["date"] = world_bank["date"].astype(int)  # năm kiểu số thay vì chuỗi
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert kq["NY.GDP.PCAP.PP.KD"].notna().sum() == 3

    def test_chap_nhan_ten_cot_gdp_la_value(self, ember, world_bank):
        world_bank = world_bank.rename(columns={"NY.GDP.PCAP.PP.KD": "value"})
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020) == 5.0

    def test_dung_df_luc_khoi_tao_khi_khong_truyen_tham_so(self, ember, world_bank):
        kq = tao_pt(df_yearly=ember, df_world_bank=world_bank).hop_nhat_gdp()
        assert len(kq) == len(ember)

    def test_khong_lam_thay_doi_hai_dataframe_dau_vao(self, ember, world_bank):
        ember_goc, wb_goc = ember.copy(deep=True), world_bank.copy(deep=True)
        tao_pt().hop_nhat_gdp(ember, world_bank)
        assert_frame_equal(ember, ember_goc)
        assert_frame_equal(world_bank, wb_goc)

    # --- khóa trùng ---
    def test_khoa_trung_trong_ember(self, ember, world_bank):
        ember = pd.concat([ember, ember.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="Ember.*trùng"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_khoa_trung_trong_world_bank(self, ember, world_bank):
        world_bank = pd.concat([world_bank, world_bank.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="World Bank.*trùng"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_khoa_trung_sau_khi_chuan_hoa_iso3(self, ember, world_bank):
        # "vnm" và "VNM " cùng năm 2019 thực chất là một khóa
        ember.loc[0, "ISO 3 code"] = "vnm"
        ember.loc[1, "ISO 3 code"] = "VNM "
        ember.loc[1, "Year"] = 2019
        with pytest.raises(ValueError, match="trùng"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    # --- dữ liệu không hợp lệ ---
    def test_nam_khong_hop_le_trong_ember(self, ember, world_bank):
        ember["Year"] = ember["Year"].astype(object)
        ember.loc[0, "Year"] = "không rõ"
        with pytest.raises(ValueError, match="Ember.*không hợp lệ"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_nam_khong_hop_le_trong_world_bank(self, ember, world_bank):
        world_bank.loc[0, "date"] = "n/a"
        with pytest.raises(ValueError, match="World Bank.*không hợp lệ"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_thieu_cot_gdp(self, ember, world_bank):
        with pytest.raises(KeyError, match="GDP"):
            tao_pt().hop_nhat_gdp(ember, world_bank.drop(columns=["NY.GDP.PCAP.PP.KD"]))

    def test_thieu_cot_iso3_world_bank(self, ember, world_bank):
        with pytest.raises(KeyError, match="ISO3"):
            tao_pt().hop_nhat_gdp(ember, world_bank.drop(columns=["countryiso3code"]))

    def test_thieu_cot_nam_ember(self, ember, world_bank):
        with pytest.raises(KeyError, match="Year"):
            tao_pt().hop_nhat_gdp(ember.drop(columns=["Year"]), world_bank)

    def test_dataframe_ember_rong(self, world_bank):
        with pytest.raises(ValueError, match="Ember.*rỗng"):
            tao_pt().hop_nhat_gdp(pd.DataFrame(), world_bank)

    def test_dataframe_world_bank_rong(self, ember):
        with pytest.raises(ValueError, match="World Bank.*rỗng"):
            tao_pt().hop_nhat_gdp(ember, pd.DataFrame())

    def test_khong_truyen_df_nao_va_khoi_tao_none(self):
        with pytest.raises(ValueError, match="rỗng"):
            tao_pt().hop_nhat_gdp()


# ===========================================================================
# Quy trình đầy đủ: tong_hop()
# ===========================================================================
class TestTongHopToanBo:
    @pytest.fixture
    def wb(self):
        return pd.DataFrame(
            {"countryiso3code": ["VNM", "LAO"], "date": ["2020", "2020"], "value": [10500.0, 8000.0]}
        )

    def test_tu_du_lieu_thang(self, wb):
        df = pd.concat(
            [
                tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Solar=1.0, Coal=2.0),
                tao_df_thang("KHM", "Cambodia", 2020, Hydro=1.0, Solar=0.0, Coal=3.0),
            ],
            ignore_index=True,
        )
        kq = tao_pt(df_monthly=df, df_world_bank=wb).tong_hop()

        assert len(kq) == 2
        assert lay(kq, "ISO 3 code", "VNM", "Total Generation") == pytest.approx(48.0)
        assert lay(kq, "ISO 3 code", "VNM", "Renewable Share") == pytest.approx(50.0)
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD") == 10500.0
        # KHM không có trong World Bank: vẫn giữ dòng, GDP thiếu
        assert np.isnan(lay(kq, "ISO 3 code", "KHM", "NY.GDP.PCAP.PP.KD"))

    def test_tu_du_lieu_nam_co_san(self, wb):
        df_nam = pd.DataFrame(
            {"ISO 3 code": ["LAO"], "Year": [2020], "hydro": [90.0], "coal": [10.0]}
        )
        kq = tao_pt(df_yearly=df_nam, df_world_bank=wb).tong_hop(tu_du_lieu_thang=False)
        assert len(kq) == 1
        assert kq.loc[0, "Renewable Share"] == pytest.approx(90.0)
        assert kq.loc[0, "NY.GDP.PCAP.PP.KD"] == 8000.0

    def test_dang_dai_di_het_quy_trinh(self, wb):
        wb = pd.DataFrame({"countryiso3code": ["VNM"], "date": ["2020"], "value": [1.0]})
        kq = tao_pt(df_monthly=tao_df_dai(), df_world_bank=wb).tong_hop()
        # hydro 12, wind 12, coal 24 -> tái tạo 24 / tổng 48
        assert kq.loc[0, "Renewable Share"] == pytest.approx(50.0)
        assert kq.loc[0, "Wind Share"] == pytest.approx(25.0)
        assert kq.loc[0, "NY.GDP.PCAP.PP.KD"] == 1.0