"""
Generate Mermaid flowchart as PNG for Precipitation Derivative Project
Updated with Google TimesFM option in Step 2
"""

import base64
import requests
import zlib

mermaid_code = """
flowchart TB
    subgraph INPUT["📥 INPUT"]
        A[("🌍 Location<br/>lat, lon")]
        B[("📅 Date Range<br/>1985-2024")]
    end

    subgraph STEP1["STEP 1: DATA COLLECTION"]
        C[LivePrecipitationData]
        D[(Open-Meteo API)]
        E[Daily Precipitation DP]
    end

    subgraph STEP2["STEP 2: SEASONAL TREND"]
        F{Model Choice}
        F1["📐 FOURIER<br/>Traditional"]
        F2["🤖 TIMESFM<br/>Google AI"]
        G1["P(t) = a + bt + Σαₖsin(kωt+φₖ)"]
        G2["Transformer<br/>200M params<br/>Zero-shot"]
        H[seasonal_mean_func]
    end

    subgraph STEP3["STEP 3: DECOMPOSITION & VOLATILITY"]
        I[SeasonalityDecompose]
        K["Trend + Seasonal + Residual"]
        L[VolatilityModeling]
        M[vol_spline]
        N[Standardized Residuals]
    end

    subgraph STEP4["STEP 4: OU CALIBRATION"]
        O[OUCalibrator]
        P["κ = -ln(ρ) mean reversion"]
        Q["σ volatility"]
        R[ou_params]
    end

    subgraph STEP5["STEP 5: MONTE CARLO"]
        S[PrecipitationDerivativePricer]
        T["dP = κ(P̄-P)dt + σdW + jumps"]
        V["10,000 Simulations"]
        W[Cumulative Distribution]
    end

    subgraph STEP6["STEP 6: PAYOFF & RISK"]
        X[PayoffAnalyzer]
        Y{Contract Type}
        Y1["DRI: max(0, Strike-Actual)"]
        Y2["ERI: max(0, Actual-Strike)"]
        Y3["CPI: Call/Put"]
        Z["VaR, CVaR, Expected Profit"]
    end

    subgraph OUTPUT["📊 OUTPUT"]
        AA[Contract Valuation]
        AB[Risk Report]
    end

    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F -->|Traditional| F1
    F -->|Advanced| F2
    F1 --> G1
    F2 --> G2
    G1 --> H
    G2 --> H
    E --> I
    I --> K
    K --> L
    L --> M
    K --> N
    M --> N
    N --> O
    O --> P
    O --> Q
    P --> R
    Q --> R
    R --> S
    M --> S
    H --> S
    S --> T
    T --> V
    V --> W
    W --> X
    X --> Y
    Y -->|Drought| Y1
    Y -->|Excess| Y2
    Y -->|Cumulative| Y3
    Y1 --> Z
    Y2 --> Z
    Y3 --> Z
    Z --> AA
    Z --> AB
"""

def encode_mermaid(mermaid_code):
    """Encode mermaid code for mermaid.ink API"""
    json_str = '{"code":"' + mermaid_code.replace('\n', '\\n').replace('"', '\\"') + '","mermaid":{"theme":"default"}}'
    compressed = zlib.compress(json_str.encode('utf-8'), 9)
    encoded = base64.urlsafe_b64encode(compressed).decode('utf-8')
    return encoded

def main():
    print("Generating flowchart PNG...")

    encoded = encode_mermaid(mermaid_code)
    url = f"https://mermaid.ink/img/pako:{encoded}"

    print(f"Fetching from mermaid.ink...")

    response = requests.get(url, timeout=30)

    if response.status_code == 200:
        output_path = "/home/gis/Sigma/weather_derivative_google_ai/precipitation/precipitation_derivative_flowchart.png"
        with open(output_path, 'wb') as f:
            f.write(response.content)
        print(f"✓ Saved to: {output_path}")
        print(f"  File size: {len(response.content):,} bytes")
    else:
        print(f"✗ Failed: HTTP {response.status_code}")
        print("Trying alternative method...")

        # Alternative: use kroki.io
        import json
        kroki_url = "https://kroki.io/mermaid/png"
        response = requests.post(kroki_url, data=mermaid_code.encode('utf-8'), timeout=30)

        if response.status_code == 200:
            output_path = "/home/gis/Sigma/weather_derivative_google_ai/precipitation/precipitation_derivative_flowchart.png"
            with open(output_path, 'wb') as f:
                f.write(response.content)
            print(f"✓ Saved to: {output_path}")

if __name__ == "__main__":
    main()
