"""
==============================================================================
DATA CLEANING MODULE - Precipitation Data Fetching and Preprocessing
==============================================================================

PURPOSE:
    This module is responsible for fetching historical precipitation data from the
    Open-Meteo Archive API. It retrieves daily precipitation totals for use in
    precipitation derivative pricing.

WHY IS THIS NEEDED?
    Precipitation derivatives are financial instruments whose value depends on
    rainfall conditions. To price these derivatives, we need historical precipitation
    data to calibrate our models and understand typical rainfall patterns.

DATA SOURCE:
    Open-Meteo Archive API (https://archive-api.open-meteo.com)
    - Free to use, no API key required
    - Provides historical weather data worldwide
    - Returns precipitation in inches or millimeters

KEY CONCEPT - Daily Precipitation (DP):
    DP = Total precipitation in a 24-hour period (inches)

    This is the standard metric for precipitation derivative contracts.
    Common contract types include:
    - Cumulative Precipitation Index (CPI)
    - Drought Index (DI) - deficit from normal
    - Excess Rainfall Index (ERI) - surplus above threshold

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import requests  # For making HTTP requests to the Open-Meteo API
import pandas as pd  # For data manipulation and DataFrame operations


# =============================================================================
# MAIN CLASS: LivePrecipitationData
# =============================================================================

class LivePrecipitationData:
    """
    A class to fetch and process historical precipitation data from Open-Meteo API.

    This class handles:
    1. Connecting to the Open-Meteo Archive API
    2. Fetching daily precipitation totals for any location
    3. Returning data as a pandas DataFrame for further analysis

    Attributes:
        url (str): The base URL for the Open-Meteo Archive API
        lat (float): Latitude of the location (e.g., 40.7128 for NYC)
        lon (float): Longitude of the location (e.g., -74.0060 for NYC)

    Example Usage:
        >>> precip = LivePrecipitationData(lat=40.7128, lon=-74.0060)  # NYC
        >>> df = precip.get_data(start_date="1985-01-01", end_date="2023-12-31")
        >>> print(df['DP'].sum())  # Total precipitation over the period
    """

    def __init__(self, lat, lon):
        """
        Initialize the LivePrecipitationData fetcher with a specific location.

        Parameters:
            lat (float): Latitude of the location
                        - Positive values = North of equator
                        - Negative values = South of equator
                        - Range: -90 to +90

            lon (float): Longitude of the location
                        - Positive values = East of Prime Meridian
                        - Negative values = West of Prime Meridian
                        - Range: -180 to +180

        Example Coordinates:
            - New York City: lat=40.7128, lon=-74.0060
            - Chicago: lat=41.88, lon=-87.63
            - London: lat=51.5074, lon=-0.1278
            - Houston: lat=29.7604, lon=-95.3698
        """
        # Open-Meteo Archive API endpoint for historical weather data
        self.url = "https://archive-api.open-meteo.com/v1/archive"

        # Store the geographic coordinates
        self.lat = lat
        self.lon = lon


    def get_data(self, start_date, end_date, unit="inch"):
        """
        Fetch historical precipitation data for the specified date range.

        This method:
        1. Constructs an API request with the specified parameters
        2. Sends the request to Open-Meteo
        3. Parses the JSON response
        4. Returns a clean DataFrame indexed by date

        Parameters:
            start_date (str): Start date in "YYYY-MM-DD" format
                             Example: "2020-01-01"

            end_date (str): End date in "YYYY-MM-DD" format
                           Example: "2023-12-31"

            unit (str): Precipitation unit - "inch" or "mm"
                       Default: "inch" (standard for US contracts)

        Returns:
            pd.DataFrame: A DataFrame with the following columns:
                - DP: Daily Precipitation (inches or mm)
                - rain: Rain component (inches or mm)
                - snowfall: Snowfall water equivalent (inches or mm)

            The DataFrame is indexed by date (datetime index).

        API Response Structure:
            The Open-Meteo API returns JSON in this format:
            {
                "daily": {
                    "time": ["2020-01-01", "2020-01-02", ...],
                    "precipitation_sum": [0.12, 0.00, ...],
                    "rain_sum": [0.10, 0.00, ...],
                    "snowfall_sum": [0.02, 0.00, ...]
                }
            }
        """
        # =====================================================================
        # STEP 1: Construct API Request Parameters
        # =====================================================================
        params = {
            # Geographic location
            "latitude": self.lat,
            "longitude": self.lon,

            # Date range for historical data
            "start_date": start_date,
            "end_date": end_date,

            # What data we want: daily precipitation components
            "daily": "precipitation_sum,rain_sum,snowfall_sum",

            # Timezone handling
            "timezone": "auto",

            # Precipitation unit
            "precipitation_unit": unit
        }

        # =====================================================================
        # STEP 2: Send Request and Get Response
        # =====================================================================
        response = requests.get(self.url, params=params)
        data = response.json()

        # =====================================================================
        # STEP 3: Convert to DataFrame and Clean Data
        # =====================================================================
        df = pd.DataFrame(data['daily'])

        # Convert the 'time' column to datetime
        df['time'] = pd.to_datetime(df['time'])

        # Rename columns to intuitive names
        df = df.rename(columns={
            'precipitation_sum': 'DP',  # Daily Precipitation (total)
            'rain_sum': 'rain',          # Rain component
            'snowfall_sum': 'snowfall',  # Snowfall (water equivalent)
            'time': 'date'
        })

        # =====================================================================
        # STEP 4: Handle Missing Values
        # =====================================================================
        # Replace NaN with 0 for precipitation (no precipitation = 0)
        df['DP'] = df['DP'].fillna(0)
        df['rain'] = df['rain'].fillna(0)
        df['snowfall'] = df['snowfall'].fillna(0)

        # =====================================================================
        # STEP 5: Set Date as Index and Return
        # =====================================================================
        return df.set_index('date')


# =============================================================================
# STANDALONE EXECUTION / TESTING
# =============================================================================

if __name__ == "__main__":
    """
    This block runs when the script is executed directly (not imported).
    It demonstrates how to use the LivePrecipitationData class.

    Example: Fetch precipitation data for Houston for November 2024
    """

    # -------------------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------------------
    # Houston Coordinates (high precipitation location for good demo):
    houston_precip = LivePrecipitationData(lat=29.7604, lon=-95.3698)

    # -------------------------------------------------------------------------
    # Fetch Data
    # -------------------------------------------------------------------------
    print("Fetching precipitation data for Houston (2024-01-01 to 2024-11-30)...")
    df_houston = houston_precip.get_data(start_date="2024-01-01", end_date="2024-11-30")

    # -------------------------------------------------------------------------
    # Display Results
    # -------------------------------------------------------------------------
    print("\nFirst 10 days:")
    print(df_houston.head(10))

    print(f"\nSummary Statistics:")
    print(f"  Total precipitation: {df_houston['DP'].sum():.2f} inches")
    print(f"  Average daily: {df_houston['DP'].mean():.3f} inches")
    print(f"  Max daily: {df_houston['DP'].max():.2f} inches")
    print(f"  Days with rain: {(df_houston['DP'] > 0).sum()} days")
    print(f"  Days without rain: {(df_houston['DP'] == 0).sum()} days")
