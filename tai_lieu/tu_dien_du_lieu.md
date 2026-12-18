# Từ điển dữ liệu – Dự án cơ cấu sản lượng điện và GDP

## 1. Mục đích

Từ điển dữ liệu mô tả tên, kiểu dữ liệu, ý nghĩa và đơn vị đo của các thuộc tính trong ba bộ dữ liệu được sử dụng trong dự án:

1. Ember Monthly.
2. Ember Yearly.
3. World Bank GDP per capita, PPP.

Tài liệu giúp thống nhất cách hiểu dữ liệu, hỗ trợ khảo sát chất lượng, tiền xử lý và kết hợp các bộ dữ liệu.

---

## 2. Ember Monthly

**Mô tả:** Bộ dữ liệu ghi nhận sản lượng điện, tỷ trọng sản lượng điện và lượng phát thải theo nguồn điện, quốc gia/khu vực và tháng.

- Kích thước: **93.995 dòng × 23 cột**.
- Thời gian: **2010-01 đến 2026-11**.
- Nguồn & giấy phép: Ember Electricity Data Explorer (`CC BY 4.0`).
- Không phát hiện dòng trùng lặp hoàn toàn.
- Khóa khảo sát `(ISO 3 code, Date, Electricity source)`: không phát hiện trùng.

| Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|
| `Area` | String | Tên quốc gia hoặc khu vực được ghi nhận | — | Chuỗi tên tiếng Anh |
| `ISO 3 code` | String | Mã quốc gia gồm 3 ký tự theo ISO 3166-1 alpha-3 | — | 3 chữ cái ASCII in hoa (thiếu khi là `Region`) |
| `Date` | String | Thời điểm ghi nhận dữ liệu theo tháng | YYYY-MM-DD | `2010-01-01` đến `2026-11-01` |
| `Area type` | String | Loại khu vực: quốc gia/nền kinh tế hoặc khu vực tổng hợp | — | `Country or economy`, `Region` |
| `Electricity source` | String | Nguồn điện hoặc nhóm nguồn điện được thống kê | — | Các nguồn phát điện và nhóm tổng hợp Ember |
| `Is aggregated source` | Boolean | Cho biết nguồn điện có phải nhóm nguồn tổng hợp hay không | True/False | `True`, `False` |
| `Generation (TWh)` | Float | Sản lượng điện được tạo ra từ nguồn điện tương ứng | TWh | `>= 0` (trừ `Net Imports` có thể âm) |
| `Generation YoY change (TWh)` | Float | Mức thay đổi sản lượng điện so với cùng kỳ năm trước | TWh | Số thực (âm/dương) |
| `Generation YoY change (%)` | Float | Tỷ lệ thay đổi sản lượng điện so với cùng kỳ năm trước | % | Số thực (âm/dương) |
| `Share of generation (%)` | Float | Tỷ trọng sản lượng của nguồn điện trong tổng sản lượng điện | % | `[0, 100]` |
| `Share of generation YoY change (% points)` | Float | Mức thay đổi tỷ trọng sản lượng điện so với cùng kỳ năm trước | Điểm phần trăm | `[-100, 100]` |
| `Emissions (MtCO2e)` | Float | Lượng phát thải khí nhà kính từ sản xuất điện | MtCO2e | `>= 0` |
| `Emissions YoY change (MtCO2e)` | Float | Mức thay đổi lượng phát thải so với cùng kỳ năm trước | MtCO2e | Số thực |
| `Emissions YoY change (%)` | Float | Tỷ lệ thay đổi lượng phát thải so với cùng kỳ năm trước | % | Số thực |
| `Share of emissions (%)` | Float | Tỷ trọng phát thải của nguồn điện trong tổng phát thải | % | `[0, 100]` |
| `Emissions intensity (gCO2e/kWh)` | Float | Cường độ phát thải trên mỗi kWh điện | gCO2e/kWh | `>= 0` |
| `Continent` | String | Châu lục mà quốc gia thuộc về | — | `Europe` (thiếu khi `Area type = Region`) |
| `Ember region` | String | Khu vực địa lý theo phân loại của Ember | — | `Europe` (thiếu khi `Area type = Region`) |
| `EU member` | Boolean | Cho biết quốc gia có thuộc Liên minh châu Âu hay không | True/False | `True`, `False` |
| `OECD member` | Boolean | Cho biết quốc gia có thuộc OECD hay không | True/False | `True`, `False` |
| `G20 member` | Boolean | Cho biết quốc gia có thuộc G20 hay không | True/False | `True`, `False` |
| `G7 member` | Boolean | Cho biết quốc gia có thuộc G7 hay không | True/False | `True`, `False` |
| `ASEAN member` | Boolean | Cho biết quốc gia có thuộc ASEAN hay không | True/False | `True`, `False` |

### 2.1. Đặc điểm chất lượng dữ liệu

- `ISO 3 code`, `Continent` và `Ember region` cùng thiếu **2.882 giá trị (3,07%)**. Theo kết quả khảo sát, số dòng thiếu này trùng với số bản ghi có `Area type = Region`.
- Các trường thay đổi so với cùng kỳ năm trước có dữ liệu thiếu. Cần xem xét khả năng không có dữ liệu kỳ trước hoặc không đủ cơ sở tính toán.
- Không phát hiện dòng trùng lặp hoàn toàn và không phát hiện trùng theo khóa `(ISO 3 code, Date, Electricity source)`.
- Có các giá trị nhỏ hơn 0 hoặc rất lớn ở một số chỉ tiêu. Không nên tự động xem chúng là lỗi; cần kiểm tra ngữ cảnh và định nghĩa của nguồn dữ liệu.

---

## 3. Ember Yearly

**Mô tả:** Bộ dữ liệu có cấu trúc tương tự Ember Monthly nhưng ghi nhận dữ liệu theo năm.

- Kích thước: **27.541 dòng × 23 cột**.
- Thời gian: **1985–2025**, gồm 41 năm.
- Nguồn & giấy phép: Ember Electricity Data Explorer (`CC BY 4.0`).
- Không phát hiện dòng trùng lặp hoàn toàn.
- Khóa khảo sát `(ISO 3 code, Year, Electricity source)`: không phát hiện trùng.

| Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|
| `Area` | String | Tên quốc gia hoặc khu vực được ghi nhận | — | Chuỗi tên tiếng Anh |
| `ISO 3 code` | String | Mã quốc gia gồm 3 ký tự theo ISO 3166-1 alpha-3 | — | 3 chữ cái ASCII in hoa (thiếu khi là `Region`) |
| `Year` | Integer | Năm ghi nhận dữ liệu | Năm | `1985` đến `2025` |
| `Area type` | String | Loại khu vực: quốc gia/nền kinh tế hoặc khu vực tổng hợp | — | `Country or economy`, `Region` |
| `Electricity source` | String | Nguồn điện hoặc nhóm nguồn điện được thống kê | — | Các nguồn phát điện và nhóm tổng hợp Ember |
| `Is aggregated source` | Boolean | Cho biết nguồn điện có phải nhóm nguồn tổng hợp hay không | True/False | `True`, `False` |
| `Generation (TWh)` | Float | Sản lượng điện được tạo ra từ nguồn điện tương ứng | TWh | `>= 0` (trừ `Net Imports` có thể âm) |
| `Generation YoY change (TWh)` | Float | Mức thay đổi sản lượng điện so với năm trước | TWh | Số thực (âm/dương) |
| `Generation YoY change (%)` | Float | Tỷ lệ thay đổi sản lượng điện so với năm trước | % | Số thực (âm/dương) |
| `Share of generation (%)` | Float | Tỷ trọng sản lượng của nguồn điện trong tổng sản lượng điện | % | `[0, 100]` |
| `Share of generation YoY change (% points)` | Float | Mức thay đổi tỷ trọng sản lượng điện so với năm trước | Điểm phần trăm | `[-100, 100]` |
| `Emissions (MtCO2e)` | Float | Lượng phát thải khí nhà kính từ sản xuất điện | MtCO2e | `>= 0` |
| `Emissions YoY change (MtCO2e)` | Float | Mức thay đổi lượng phát thải so với năm trước | MtCO2e | Số thực |
| `Emissions YoY change (%)` | Float | Tỷ lệ thay đổi lượng phát thải so với năm trước | % | Số thực |
| `Share of emissions (%)` | Float | Tỷ trọng phát thải của nguồn điện trong tổng phát thải | % | `[0, 100]` |
| `Emissions intensity (gCO2e/kWh)` | Float | Cường độ phát thải trên mỗi kWh điện | gCO2e/kWh | `>= 0` |
| `Continent` | String | Châu lục mà quốc gia thuộc về | — | `Europe` (thiếu khi `Area type = Region`) |
| `Ember region` | String | Khu vực địa lý theo phân loại của Ember | — | `Europe` (thiếu khi `Area type = Region`) |
| `EU member` | Boolean | Cho biết quốc gia có thuộc Liên minh châu Âu hay không | True/False | `True`, `False` |
| `OECD member` | Boolean | Cho biết quốc gia có thuộc OECD hay không | True/False | `True`, `False` |
| `G20 member` | Boolean | Cho biết quốc gia có thuộc G20 hay không | True/False | `True`, `False` |
| `G7 member` | Boolean | Cho biết quốc gia có thuộc G7 hay không | True/False | `True`, `False` |
| `ASEAN member` | Boolean | Cho biết quốc gia có thuộc ASEAN hay không | True/False | `True`, `False` |

### 3.1. Đặc điểm chất lượng dữ liệu

- `ISO 3 code`, `Continent` và `Ember region` cùng thiếu **572 giá trị (2,08%)**. Theo kết quả khảo sát, số dòng thiếu này trùng với số bản ghi có `Area type = Region`.
- `Emissions YoY change (%)` thiếu **9.060 giá trị (32,90%)**; `Emissions intensity (gCO2e/kWh)` thiếu **6.708 giá trị (24,36%)**.
- Các trường thay đổi so với năm trước có dữ liệu thiếu; cần xem xét khả năng không có dữ liệu của năm liền trước.
- Không phát hiện dòng trùng lặp hoàn toàn và không phát hiện trùng theo khóa `(ISO 3 code, Year, Electricity source)`.
- Có một số giá trị âm hoặc rất lớn ở các chỉ tiêu sản lượng, tỷ trọng và thay đổi phần trăm. Cần kiểm tra ngữ cảnh trước khi xử lý.

---

## 4. World Bank GDP

**Mô tả:** Bộ dữ liệu ghi nhận GDP bình quân đầu người theo sức mua tương đương (PPP), với chỉ số `NY.GDP.PCAP.PP.KD`: GDP per capita, PPP (constant 2021 international $).

- Kích thước: **6.916 dòng × 10 cột**.
- Thời gian: **2000–2025**.
- Nguồn & giấy phép: World Bank Open Data — WDI API (`CC BY 4.0`).
- Có **567 giá trị `value` bị thiếu (8,20%)**.
- Có **130 giá trị `countryiso3code` bị thiếu (1,88%)**.
- `unit` và `obs_status` thiếu toàn bộ giá trị trong dữ liệu được khảo sát.

| Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|
| `country_id` | String | Mã định danh quốc gia hoặc nền kinh tế trong hệ thống World Bank | — | Chuỗi mã 2 ký tự World Bank |
| `country_name` | String | Tên quốc gia hoặc nền kinh tế | — | Chuỗi tên tiếng Anh |
| `countryiso3code` | String | Mã quốc gia gồm 3 ký tự theo ISO 3166-1 alpha-3 | — | 3 chữ cái ASCII in hoa hoặc rỗng/thiếu (1,88%) |
| `indicator_id` | String | Mã định danh chỉ số kinh tế được thống kê | — | `NY.GDP.PCAP.PP.KD` |
| `indicator_name` | String | Tên đầy đủ của chỉ số kinh tế | — | `GDP per capita, PPP (constant 2021 international $)` |
| `date` | Integer | Năm ghi nhận dữ liệu | Năm | `2000` đến `2025` |
| `value` | Float | Giá trị GDP bình quân đầu người theo sức mua tương đương | International dollar (2021 PPP) | `> 0` hoặc `NaN` (thiếu 8,20%) |
| `unit` | Float | Trường đơn vị đo do API World Bank cung cấp | — | Thiếu toàn bộ (100% `NaN`) |
| `obs_status` | Float | Trường trạng thái quan sát do API World Bank cung cấp | — | Thiếu toàn bộ (100% `NaN`) |
| `decimal` | Integer | Thông tin về số chữ số thập phân của chỉ số | Số chữ số | Số nguyên không âm (`0`) |

### 4.1. Đặc điểm chất lượng dữ liệu

- `value` thiếu **567 dòng (8,20%)**.
- `countryiso3code` thiếu **130 dòng (1,88%)**. Đây là trường định danh quan trọng khi ghép dữ liệu World Bank với Ember ở cấp quốc gia.
- `unit` và `obs_status` thiếu **6.916 dòng (100%)** trong dữ liệu khảo sát; hai trường này không cung cấp thông tin hữu ích cho phân tích hiện tại.
- Không phát hiện dòng trùng lặp hoàn toàn.
- Khi kiểm tra khóa `(countryiso3code, indicator_id, date)` trên dữ liệu ban đầu, có **104 dòng bị đánh dấu trùng**. Sau khi chuẩn hóa chuỗi rỗng hoặc chỉ chứa khoảng trắng trong `countryiso3code` thành giá trị thiếu, số dòng bị đánh dấu trùng là **130**. Các dòng trùng khóa sau chuẩn hóa đều có `countryiso3code` bị thiếu; không phát hiện khóa trùng có mã ISO3 hợp lệ.
- Khi ghép với Ember ở cấp quốc gia, cần loại bỏ các bản ghi thiếu `countryiso3code`. Cũng cần xử lý các bản ghi thiếu `value` tùy theo yêu cầu phân tích.

---

## 5. Dữ liệu sau làm sạch và hợp nhất

### 5.1. `ember_monthly_clean.csv` (`37.021` dòng × `8` cột, `2010–2025`, 37 quốc gia)

| Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|
| `country` | String | Tên quốc gia châu Âu | — | 37 quốc gia chuẩn hóa |
| `iso3` | String | Mã quốc gia ISO 3166-1 alpha-3 | — | 3 chữ cái in hoa |
| `date` | String | Ngày đầu tháng ghi nhận | YYYY-MM-DD | `2010-01-01` đến `2025-12-01` |
| `year` | Integer | Năm ghi nhận | Năm | `2010` đến `2025` |
| `month` | Integer | Tháng ghi nhận | Tháng | `1` đến `12` |
| `season` | String | Mùa theo quy ước `cau_hinh.yaml` | — | `Winter`, `Spring`, `Summer`, `Autumn` |
| `source` | String | Tên nguồn điện chuẩn hóa | — | 10 nguồn chuẩn (`hydro`, `wind`, `solar`, `coal`, `gas`, `other_fossil`, `nuclear`, `bioenergy`, `other_renewables`, `net_imports`) |
| `generation_twh` | Float | Sản lượng điện theo tháng | TWh | `>= 0` (riêng `net_imports` có thể âm) |

### 5.2. `ember_yearly_clean.csv` (`9.337` dòng × `5` cột, `2000–2025`, 37 quốc gia)

| Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|
| `country` | String | Tên quốc gia châu Âu | — | 37 quốc gia (36 nước 2000–2004, 2023–2025; 37 nước 2005–2022) |
| `iso3` | String | Mã quốc gia ISO 3166-1 alpha-3 | — | 3 chữ cái in hoa |
| `year` | Integer | Năm ghi nhận | Năm | `2000` đến `2025` |
| `source` | String | Tên nguồn điện chuẩn hóa | — | 10 nguồn chuẩn giống Ember Monthly |
| `generation_twh` | Float | Sản lượng điện theo năm | TWh | `>= 0` (riêng `net_imports` có thể âm) |

### 5.3. `world_bank_clean.csv` (`6.245` dòng × `5` cột, `2000–2025`)

| Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|
| `country` | String | Tên quốc gia/nền kinh tế | — | Chuỗi chuẩn hóa, không rỗng |
| `iso3` | String | Mã quốc gia ISO 3166-1 alpha-3 | — | 3 chữ cái in hoa |
| `year` | Integer | Năm ghi nhận | Năm | `2000` đến `2025` |
| `gdp_per_capita_ppp_2021` | Float | GDP bình quân đầu người PPP | International dollar (2021 PPP) | `> 0`, không còn `NaN` |
| `gdp_tier` | String | Nhóm GDP phân tầng quartile theo từng năm | — | `Q1_thap`, `Q2_trung_binh_thap`, `Q3_trung_binh_cao`, `Q4_cao` |

### 5.4. Bảng tổng hợp và hợp nhất Giai đoạn 2 (`df_merged`, `954` dòng × `22` cột từ Ember Yearly)

| Nhóm cột | Tên cột | Kiểu dữ liệu | Ý nghĩa | Đơn vị | Miền giá trị / Quy ước |
|---|---|---|---|---|---|
| Định danh | `country`, `iso3`, `Year` | String, String, Integer | Khóa quốc gia và năm | — / Năm | 37 quốc gia châu Âu, `2000–2025` |
| Sản lượng nguồn | `bioenergy`, `coal`, `gas`, `hydro`, `nuclear`, `other_fossil`, `other_renewables`, `solar`, `wind` | Float | Sản lượng từng nguồn nội địa sau pivot | TWh | `>= 0` hoặc `NaN` nếu quốc gia không phát nguồn đó |
| Sản lượng tổng hợp | `Renewable Generation`, `Fossil Generation`, `Total Generation` | Float | Tổng tái tạo, tổng hóa thạch, tổng phát điện nội địa (`tai_tao + hoa_thach + hat_nhan`) | TWh | `> 0` (trừ trường hợp tổng nguồn bằng 0) |
| Tỷ trọng (nhãn & chỉ số) | `Renewable Share`, `Fossil Share`, `Hydro Share`, `Wind Share`, `Solar Share` | Float | Tỷ trọng so với `Total Generation` | % | `[0, 100]` |
| Kinh tế | `NY.GDP.PCAP.PP.KD`, `gdp_tier` | Float, String | GDP PPP và nhóm phân tầng GDP | 2021 PPP $ / — | 946 dòng có đủ dữ liệu; 8 dòng Kosovo (`2000–2007`) để `NaN` |

---

## 6. Lưu ý khi sử dụng dữ liệu

1. **Phân biệt quốc gia và khu vực:** `Area type` cho biết bản ghi thuộc quốc gia/nền kinh tế hay khu vực tổng hợp. Nếu phân tích ở cấp quốc gia, cần lọc `Country or economy`.
2. **Phân biệt nguồn thành phần và nguồn tổng hợp:** `Is aggregated source` cho biết nguồn điện có phải nhóm tổng hợp hay không. Không cộng các nhóm như `Total generation`, `Renewables`, `Fossil` với các nguồn thành phần tương ứng vì có thể dẫn đến tính trùng.
3. **Không nhầm tỷ trọng với sản lượng:** `Generation (TWh)` là sản lượng điện; `Share of generation (%)` là tỷ trọng trong tổng sản lượng điện.
4. **Kiểm tra giá trị bất thường:** Giá trị âm hoặc rất lớn không mặc nhiên là lỗi. Cần đối chiếu định nghĩa chỉ tiêu và bối cảnh trước khi loại bỏ hoặc điều chỉnh.
5. **Xử lý giá trị thiếu có căn cứ:** Không nên thay thế mọi giá trị thiếu bằng 0. Cần phân biệt trường hợp không có dữ liệu, không áp dụng và không đủ cơ sở tính toán.
6. **Dữ liệu tháng và năm:** Ember Monthly phù hợp với phân tích biến động theo tháng; Ember Yearly phù hợp hơn cho việc ghép với World Bank theo năm. Không cộng trực tiếp các tỷ lệ phần trăm theo tháng để tạo tỷ lệ năm.

