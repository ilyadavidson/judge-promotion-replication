"""
constants.py

Static reference data: circuit <-> district/state mappings, circuit region
buckets, and the president/party lookup used to derive copartisanship.
"""

import pandas as pd

circuits_to_district = {
    "1st": dict(appellate=["First Circuit"],
                district=["Maine", "Massachusetts", "New Hampshire", "Puerto Rico", "Rhode Island"]),
    "2nd": dict(appellate=["Second Circuit"],
                district=["Connecticut", "New York", "Vermont"]),
    "3rd": dict(appellate=["Third Circuit"],
                district=["Delaware", "New Jersey", "Pennsylvania", "Virgin Islands"]),
    "4th": dict(appellate=["Fourth Circuit"],
                district=["Maryland", "North Carolina", "South Carolina", "Virginia", "West Virginia"]),
    "5th": dict(appellate=["Fifth Circuit"],
                district=["Louisiana", "Mississippi", "Texas"]),
    "6th": dict(appellate=["Sixth Circuit"],
                district=["Kentucky", "Michigan", "Ohio", "Tennessee"]),
    "7th": dict(appellate=["Seventh Circuit"],
                district=["Illinois", "Indiana", "Wisconsin"]),
    "8th": dict(appellate=["Eighth Circuit"],
                district=["Arkansas", "Iowa", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"]),
    "9th": dict(appellate=["Ninth Circuit"],
                district=["Alaska", "Arizona", "California", "Hawaii", "Idaho", "Montana",
                          "Nevada", "Oregon", "Washington", "Guam", "Northern Mariana Islands"]),
    "10th": dict(appellate=["Tenth Circuit"],
                 district=["Colorado", "Kansas", "New Mexico", "Oklahoma", "Utah", "Wyoming"]),
    "11th": dict(appellate=["Eleventh Circuit"],
                 district=["Alabama", "Florida", "Georgia"]),
    "dc": dict(appellate=["D.C. Circuit"],
               district=["District of Columbia"]),
}

circuit_region_map = {
    '1st': 'East',
    '2nd': 'East',
    '3rd': 'East',
    '4th': 'East',
    '5th': 'South',
    '11th': 'South',
    '6th': 'Central',
    '7th': 'Central',
    '8th': 'Central',
    '10th': 'Central',
    '9th': 'West',
    'dc' : 'East'
    # anything else (or missing) will be NaN for now
}

def circuits():
    """Return a list of all available circuit codes (e.g. ['1st','2nd',...,'dc'])."""
    return list(circuits_to_district.keys())

presidents = pd.DataFrame([
    ('Thomas Jefferson',       'Democratic-Republican', '1801-03-04', '1809-03-04'),
    ('James Madison',          'Democratic-Republican', '1809-03-04', '1817-03-04'),
    ('James Monroe',           'Democratic-Republican', '1817-03-04', '1825-03-04'),
    ('John Quincy Adams',      'Democratic-Republican', '1825-03-04', '1829-03-04'),
    ('Andrew Jackson',         'Democratic',      '1829-03-04', '1837-03-04'),
    ('Martin Van Buren',       'Democratic',      '1837-03-04', '1841-03-04'),
    ('William Henry Harrison', 'Whig',            '1841-03-04', '1841-04-04'),
    ('John Tyler',             'Whig',            '1841-04-04', '1845-03-04'),
    ('James K. Polk',          'Democratic',      '1845-03-04', '1849-03-04'),
    ('Zachary Taylor',         'Whig',            '1849-03-04', '1850-07-09'),
    ('Millard Fillmore',       'Whig',            '1850-07-09', '1853-03-04'),
    ('Franklin Pierce',        'Democratic',      '1853-03-04', '1857-03-04'),
    ('James Buchanan',         'Democratic',      '1857-03-04', '1861-03-04'),
    ('Abraham Lincoln',        'Republican',      '1861-03-04', '1865-04-15'),
    ('Andrew Johnson',         'Democratic',      '1865-04-15', '1869-03-04'),
    ('Ulysses S. Grant',       'Republican',      '1869-03-04', '1877-03-04'),
    ('Rutherford B. Hayes',    'Republican',      '1877-03-04', '1881-03-04'),
    ('James A. Garfield',      'Republican',      '1881-03-04', '1881-09-19'),
    ('Chester A. Arthur',      'Republican',      '1881-09-19', '1885-03-04'),
    ('Grover Cleveland',       'Democratic',      '1885-03-04', '1889-03-04'),
    ('Benjamin Harrison',      'Republican',      '1889-03-04', '1893-03-04'),
    ('Grover Cleveland',       'Democratic',      '1893-03-04', '1897-03-04'),
    ('William McKinley',       'Republican',      '1897-03-04', '1901-09-14'),
    ('Theodore Roosevelt',   'Republican',      '1901-09-14', '1909-03-04'),
    ('William Howard Taft',  'Republican',      '1909-03-04', '1913-03-04'),
    ('Woodrow Wilson',       'Democratic',      '1913-03-04', '1921-03-04'),
    ('Warren G. Harding',    'Republican',      '1921-03-04', '1923-08-02'),
    ('Calvin Coolidge',      'Republican',      '1923-08-02', '1929-03-04'),
    ('Herbert Hoover',       'Republican',      '1929-03-04', '1933-03-04'),
    ('Franklin D. Roosevelt', 'Democratic',     '1933-03-04', '1945-04-12'),
    ('Harry S. Truman',      'Democratic',      '1945-04-12', '1953-01-20'),
    ('Dwight D. Eisenhower', 'Republican',      '1953-01-20', '1961-01-20'),
    ('John F. Kennedy',      'Democratic',      '1961-01-20', '1963-11-22'),
    ('Lyndon B. Johnson',    'Democratic',      '1963-11-22', '1969-01-20'),
    ('Richard Nixon',        'Republican',      '1969-01-20', '1974-08-09'),
    ('Gerald Ford',          'Republican',      '1974-08-09', '1977-01-20'),
    ('Jimmy Carter',         'Democratic',      '1977-01-20', '1981-01-20'),
    ('Ronald Reagan',        'Republican',      '1981-01-20', '1989-01-20'),
    ('George H. W. Bush',    'Republican',      '1989-01-20', '1993-01-20'),
    ('Bill Clinton',         'Democratic',      '1993-01-20', '2001-01-20'),
    ('George W. Bush',       'Republican',      '2001-01-20', '2009-01-20'),
    ('Barack Obama',         'Democratic',      '2009-01-20', '2017-01-20'),
    ('Donald Trump',         'Republican',      '2017-01-20', '2021-01-20'),
    ('Joe Biden',            'Democratic',      '2021-01-20', '2025-01-20'),
    ('Donald Trump',         'Republican',      '2025-01-20', '2029-01-20'),  
], columns=['president', 'party', 'start', 'end'])

presidents['start'] = pd.to_datetime(presidents['start'])
presidents['end']   = pd.to_datetime(presidents['end'])

def build_pres_party_by_year(pres: pd.DataFrame, start_year=1800, end_year=2025):
    """Expand the presidents table into one row per year (mid-year sitting
    president and party), for merging onto a judge-year panel."""
    rows = []

    for year in range(start_year, end_year + 1):
        mid_year = pd.Timestamp(year=year, month=7, day=1)

        match = pres[(pres["start"] <= mid_year) & (pres["end"] > mid_year)]
        if match.empty:
            continue

        # There should be exactly one
        row = match.iloc[0]
        rows.append({
            "year": year,
            "sitting_president": row["president"],
            "party_sitting_president": row["party"],
        })

    return pd.DataFrame(rows)
