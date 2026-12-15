"""Kiem tra ket qua hop nhat Ember - World Bank.

Bon kiem tra chinh:
    1. Quoc gia Ember khong ghep duoc voi World Bank.
    2. GDP bi thieu sau khi hop nhat.
    3. Ban ghi trung khoa (ISO3, nam).
    4. So dong thay doi bat thuong so voi bang Ember dau vao.

Module doc lap, chi can pandas; khong phat ngoai le khi du lieu xau
(chi bao cao), nen co the chay sau ``TongHopDienGdp.hop_nhat_gdp``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

COT_ISO3 = ["ISO 3 code", "iso3", "countryiso3code", "Country Code"]
COT_NAM = ["Year", "year", "date"]
COT_QUOC_GIA = ["Country", "country", "Area", "country_name"]


def _tim_cot(df: pd.DataFrame, ung_vien: list[str], bat_buoc: bool = True) -> str | None:
    """Tra ve ten cot dau tien co trong df; thieu cot bat buoc thi bao KeyError."""
    cot = next((c for c in ung_vien if c in df.columns), None)
    if cot is None and bat_buoc:
        raise KeyError(f"Thieu cot, can mot trong: {ung_vien}")
    return cot


def _lay_khoa(df: pd.DataFrame) -> pd.DataFrame:
    """Tra ve bang (iso3, nam, quoc_gia) da chuan hoa, cung chi muc voi df."""
    cot_ten = _tim_cot(df, COT_QUOC_GIA, bat_buoc=False)
    khoa = pd.DataFrame(index=df.index)
    khoa["iso3"] = df[_tim_cot(df, COT_ISO3)].astype("string").str.strip().str.upper()
    khoa["nam"] = pd.to_numeric(df[_tim_cot(df, COT_NAM)], errors="coerce").astype("Int64")
    khoa["quoc_gia"] = df[cot_ten].astype("string") if cot_ten else khoa["iso3"]
    return khoa


def quoc_gia_khong_ghep_duoc(ember: pd.DataFrame, wb: pd.DataFrame) -> pd.DataFrame:
    """Liet ke quoc gia/vung cua Ember khong co ma ISO3 nao trong World Bank.

    Tham so:
        ember: Bang Ember dung de hop nhat.
        wb: Bang World Bank dung de hop nhat.

    Tra ve:
        Bang (iso3, quoc_gia, ly_do, so_dong), sap giam dan theo so_dong.
        Thuong la cac nhom tong hop (World, EU...) hoac ISO3 bi thieu.
    """
    e = _lay_khoa(ember)
    khong_ghep = e[e["iso3"].isna() | ~e["iso3"].isin(set(_lay_khoa(wb)["iso3"].dropna()))].copy()
    khong_ghep["ly_do"] = khong_ghep["iso3"].isna().map(
        {True: "thieu ISO3", False: "ISO3 khong co trong World Bank"}
    )
    return (
        khong_ghep.groupby(["iso3", "quoc_gia", "ly_do"], dropna=False)
        .size()
        .reset_index(name="so_dong")
        .sort_values("so_dong", ascending=False, ignore_index=True)
    )


def gdp_thieu(ket_qua: pd.DataFrame, chi_so_gdp: str) -> pd.DataFrame:
    """Thong ke so dong thieu GDP theo quoc gia sau khi hop nhat.

    Tham so:
        ket_qua: Bang sau khi hop nhat.
        chi_so_gdp: Ten cot GDP (world_bank_api.chi_so trong cau hinh).

    Tra ve:
        Bang (iso3, quoc_gia, so_dong, so_thieu, ty_le_thieu_%) chi gom quoc gia
        co thieu GDP, sap giam dan theo so_thieu.
    """
    k = _lay_khoa(ket_qua)
    k["thieu"] = ket_qua[chi_so_gdp].isna()
    bang = (
        k.groupby(["iso3", "quoc_gia"], dropna=False)["thieu"]
        .agg(so_dong="size", so_thieu="sum")
        .reset_index()
    )
    bang["ty_le_thieu_%"] = (bang["so_thieu"] / bang["so_dong"] * 100).round(1)
    return bang[bang["so_thieu"] > 0].sort_values("so_thieu", ascending=False, ignore_index=True)


def ban_ghi_trung(df: pd.DataFrame) -> pd.DataFrame:
    """Tra ve moi dong trung khoa (ISO3, nam), ke ca dong xuat hien dau tien.

    Tham so:
        df: Bang Ember, World Bank hoac ket qua hop nhat.

    Tra ve:
        Cac dong trung khoa, sap theo khoa de de doi chieu (rong neu khong trung).
    """
    khoa = _lay_khoa(df).reset_index(drop=True)  # dung vi tri, khong phu thuoc chi muc cua df
    trung = khoa[khoa.duplicated(subset=["iso3", "nam"], keep=False)]
    return df.iloc[trung.sort_values(["iso3", "nam"]).index]


def kiem_tra_so_dong(ember: pd.DataFrame, ket_qua: pd.DataFrame) -> dict[str, Any]:
    """So sanh so dong truoc/sau hop nhat (left join 1-1 phai giu nguyen so dong).

    Tham so:
        ember: Bang Ember dau vao cua phep hop nhat.
        ket_qua: Bang sau khi hop nhat.

    Tra ve:
        Dict gom dong_ember, dong_ket_qua, chenh_lech va bat_thuong (True neu khac 0).
    """
    chenh = len(ket_qua) - len(ember)
    return {
        "dong_ember": len(ember),
        "dong_ket_qua": len(ket_qua),
        "chenh_lech": chenh,
        "bat_thuong": chenh != 0,
    }


def kiem_tra_hop_nhat(
    ember: pd.DataFrame,
    wb: pd.DataFrame,
    ket_qua: pd.DataFrame,
    chi_so_gdp: str,
    in_bao_cao: bool = True,
) -> dict[str, Any]:
    """Chay ca bon kiem tra va (tuy chon) in tom tat ra man hinh.

    Tham so:
        ember: Bang Ember dua vao hop_nhat_gdp (sau tinh_ty_trong).
        wb: Bang World Bank dua vao hop_nhat_gdp.
        ket_qua: Bang tra ve tu hop_nhat_gdp.
        chi_so_gdp: Ten cot GDP trong ket_qua.
        in_bao_cao: True de in tom tat.

    Tra ve:
        Dict gom: so_dong, khong_ghep_duoc, gdp_thieu, trung_ember, trung_wb,
        trung_ket_qua.
    """
    kq = {
        "so_dong": kiem_tra_so_dong(ember, ket_qua),
        "khong_ghep_duoc": quoc_gia_khong_ghep_duoc(ember, wb),
        "gdp_thieu": gdp_thieu(ket_qua, chi_so_gdp),
        "trung_ember": ban_ghi_trung(ember),
        "trung_wb": ban_ghi_trung(wb),
        "trung_ket_qua": ban_ghi_trung(ket_qua),
    }
    if in_bao_cao:
        _in_bao_cao(kq, ket_qua[chi_so_gdp].isna().sum())
    return kq


def _in_bao_cao(kq: dict[str, Any], tong_thieu_gdp: int) -> None:
    """In tom tat ngan gon ket qua kiem tra."""
    sd = kq["so_dong"]
    canh_bao = "  <-- BAT THUONG" if sd["bat_thuong"] else ""
    print(f"[1] So dong: {sd['dong_ember']} -> {sd['dong_ket_qua']} "
          f"({sd['chenh_lech']:+d}){canh_bao}")
    print(f"[2] Quoc gia khong ghep duoc: {len(kq['khong_ghep_duoc'])} "
          f"({kq['khong_ghep_duoc']['so_dong'].sum()} dong)")
    print(f"[3] Dong thieu GDP: {tong_thieu_gdp} "
          f"({len(kq['gdp_thieu'])} quoc gia/vung)")
    print(f"[4] Dong trung khoa: Ember={len(kq['trung_ember'])}, "
          f"World Bank={len(kq['trung_wb'])}, ket qua={len(kq['trung_ket_qua'])}")