from pathlib import Path
import pandas as pd
import pytest

from src.co_cau_dien_gdp.cau_hinh import QuanLyCauHinh
from src.co_cau_dien_gdp.lam_sach_ember_thang import COT_DAU_RA, lam_sach_ember_thang
from src.co_cau_dien_gdp.lop_co_so import LoiDuLieuRong, LoiThieuCot

@pytest.fixture
def cau_hinh_mau() -> dict:
    return QuanLyCauHinh("cau_hinh.yaml").du_lieu

def test_gop_gio_tren_bo_va_ngoai_khoi_va_gan_mua(cau_hinh_mau: dict) -> None:
    df_test = pd.DataFrame(
        [
            {
                "Area": "Belgium",
                "ISO 3 code": "bel",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 0.3,
            },
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Offshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 0.2,
            },
        ]
    )
    ket_qua, _ = lam_sach_ember_thang(df_test, cau_hinh_mau)
    assert list(ket_qua.columns) == COT_DAU_RA
    assert len(ket_qua) == 1
    assert ket_qua.loc[0, "iso3"] == "BEL"
    assert ket_qua.loc[0, "source"] == "wind"
    assert ket_qua.loc[0, "season"] == "Summer"
    assert ket_qua.loc[0, "generation_twh"] == pytest.approx(0.5)

def test_loi_thieu_cot_va_du_lieu_rong(cau_hinh_mau: dict) -> None:
    with pytest.raises(LoiDuLieuRong):
        lam_sach_ember_thang(pd.DataFrame(), cau_hinh_mau)

    df_thieu = pd.DataFrame({"Area": ["Vietnam"]})
    with pytest.raises(LoiThieuCot):
        lam_sach_ember_thang(df_thieu, cau_hinh_mau)