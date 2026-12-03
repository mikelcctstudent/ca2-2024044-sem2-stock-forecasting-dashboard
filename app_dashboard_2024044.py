#######################
# Import libraries
import streamlit as st # This is the Streamlit framework - https://streamlit.io
import pandas as pd # For data manipulation and analysis
import plotly.graph_objects as go # We used it for creating the interactive Plotly charts - https://plotly.com/python/
# Reference for the columns (st.columns) and the tables (st.dataframe): https://docs.streamlit.io/

#######################
# Page configuration
# Here we are using layout = 'wide', and it follows Tufte's principle of data density,
# because it uses the full screen width to show more data
st.set_page_config(
    page_title = 'App Stock Price Forecasting Dashboard',
    page_icon = "IE",
    layout = 'wide',
    initial_sidebar_state = 'expanded')

# Here we reduce the space at the top of the page, so more results fit on 1 screen
st.markdown('<style>.block-container {padding-top: 3rem;}</style>', unsafe_allow_html = True)

#######################
# Load data
# These five tables were prepared in Task 8.1 of Notebook 2, and saved in Task 8.3
df_close = pd.read_csv('dash_close.csv', index_col = 'Date', parse_dates = True)
df_vader = pd.read_csv('dash_vader.csv', index_col = 'Date', parse_dates = True)
df_dash_forecasts = pd.read_csv('dash_forecasts.csv', parse_dates = ['Date'])
df_compare = pd.read_csv('dash_compare.csv')
df_final_forecasts = pd.read_csv('dash_final_forecasts.csv')

# The 5 companies that we selected in Notebook 1
companies = ['TSLA', 'AAPL', 'BA', 'DIS', 'AMZN']

# Here we write the key result of each task of the 2 notebooks, so the dashboard shows ALL our results on 1 screen
key_results = [{'Task': 'Notebook 1 - Storage', 'Key result': 'Tweets in HBase and prices in MySQL, 1,101 rows after Spark, extracted to CSV'},
               {'Task': 'Notebook 1 - Spark', 'Key result': 'VADER in Spark: 40.4% positive, 20.7% negative and 38.8% neutral tweets'},
               {'Task': 'Notebook 1 - YCSB', 'Key result': 'MongoDB had a higher throughput than MySQL in all 6 workloads'},
               {'Task': 'Notebook 1 - Streaming', 'Key result': '50 news from GNews processed with Spark and saved in HDFS and MongoDB'},
               {'Task': '1. Sentiment technique', 'Key result': 'VADER chosen: 63.99% vs TextBlob 63.30% without smileys'},
               {'Task': '2. EDA', 'Key result': 'Correlation from -0.071 to 0.114'},
               {'Task': '3. Short time series', 'Key result': 'Days without tweets = 0, sentiment of the day before, 232 train and 22 test days'},
               {'Task': '4. SARIMAX', 'Key result': 'The tweets change the RMSE by 0.21 or less'},
               {'Task': '5. LSTM', 'Key result': 'The tweets make the RMSE worse for 4 companies'},
               {'Task': '6. Tuning', 'Key result': 'The LSTM improved for 3 companies'},
               {'Task': '7. Final model', 'Key result': 'SARIMAX with tweets'}]

#######################
# Sidebar
# As we can see below, the sidebar has the title and the dropdown menu to select the company
# The user can select the company from the dropdown, and the 2 charts and 2 tables change together
with st.sidebar:
    st.title('Stock Price Forecasting Dashboard')
    st.write('CLOSE price and Twitter sentiment of 5 companies (2020)')
    # Dropdown to select the company
    selected_company = st.selectbox('Select a company:', companies)

#######################
# Style of the charts
# Here we use the same style as the charts of Task 2: white background and light grid
# This follows Tufte's principle of data-ink, because we only use colours and lines that show data
# The charts have a height of 320 pixels, so they are easy to read and all the results still fit on 1 screen
def style_chart(fig, title, y_title):
    fig.update_layout(dict(plot_bgcolor = 'white'), showlegend = True, height = 320,
                      # The bottom margin is 60 pixels, so the years (2020 and 2021) below the dates are not cut
                      margin = dict(l = 70, r = 20, t = 50, b = 60),
                      title = dict(text = title, font = dict(color = 'black')))
    # Both charts show the same dates (the last 3 months), following Tufte's principle of small multiples
    fig.update_xaxes(showgrid = True, gridwidth = 1, gridcolor = 'lightgrey',
                     showline = True, linewidth = 1, linecolor = 'black', title = 'Date',
                     range = ['2020-10-01', '2021-01-10'])
    fig.update_yaxes(showgrid = True, gridwidth = 1, gridcolor = 'lightgrey',
                     showline = True, linewidth = 1, linecolor = 'black', title = y_title)
    return fig

#######################
# Plots

# Visualisation 1: CLOSE price of 2020 and forecasts for January 2021
# A line chart is best for showing changes over time
# The 95% confidence interval is a light area around the forecast, so the user can see the uncertainty (Tufte)
def make_price_chart(ticker):
    df_f = df_dash_forecasts[df_dash_forecasts['ticker'] == ticker]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = df_close.index, y = df_close[ticker], mode = 'lines',
                             name = 'CLOSE price 2020', line = dict(width = 1, color = 'black')))
    # Reference for the filled area (fill = 'toself'): https://plotly.com/python/filled-area-plots/
    fig.add_trace(go.Scatter(x = list(df_f['Date']) + list(df_f['Date'])[::-1],
                             y = list(df_f['upper']) + list(df_f['lower'])[::-1],
                             mode = 'lines', fill = 'toself', fillcolor = 'rgba(255, 0, 0, 0.15)', line = dict(width = 0),
                             name = '95% confidence interval'))
    fig.add_trace(go.Scatter(x = df_f['Date'], y = df_f['forecast'], mode = 'lines+markers',
                             name = 'Forecast January 2021', line = dict(width = 1, color = 'red')))
    return style_chart(fig, ticker + ' - CLOSE price and forecasts', 'CLOSE price (US dollars)')

# Visualisation 2: Daily sentiment of the tweets in 2020
# A line chart with the same dates as the price, so we can compare them
# We show the price and the sentiment in two charts and not with two y axes, because they have different scales
def make_sentiment_chart(ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = df_vader.index, y = df_vader[ticker], mode = 'lines',
                             name = 'Daily VADER sentiment', opacity = 0.8, line = dict(width = 1)))
    return style_chart(fig, ticker + ' - Daily sentiment of the tweets', 'Sentiment (-1 to +1)')

# Visualisation 3: Final forecasts at 1, 3 and 5 days going forward
# A table is best when the user needs the exact numbers
# We write the values as text, because this column has the name of the model and the prices
def make_forecast_table(ticker):
    row = df_final_forecasts[df_final_forecasts['ticker'] == ticker].iloc[0]
    return pd.DataFrame([{'Day': 'Final model', 'CLOSE price (US dollars)': str(row['model'])},
                         {'Day': 'Last CLOSE (31/12/2020)', 'CLOSE price (US dollars)': str(row['CLOSE on 31/12/2020'])},
                         {'Day': '1 day (04/01/2021)', 'CLOSE price (US dollars)': str(row['1 day (04/01/2021)'])},
                         {'Day': '3 days (06/01/2021)', 'CLOSE price (US dollars)': str(row['3 days (06/01/2021)'])},
                         {'Day': '5 days (08/01/2021)', 'CLOSE price (US dollars)': str(row['5 days (08/01/2021)'])}])

# Visualisation 4: RMSE of the 4 models at 1, 3 and 5 days
# With a table, we can compare the exact RMSE of the 4 models
def make_rmse_table(ticker):
    return df_compare[df_compare['ticker'] == ticker][['model', 'RMSE 1 day', 'RMSE 3 days', 'RMSE 5 days', 'average RMSE']]

#######################
# Dashboard Main Panel
# As we can see below, the main panel has 2 columns:
# on the left, the 2 charts and the About box, and on the right, the 3 tables
col = st.columns([3, 2])

# Left column: the 2 charts of the company and, below them, the About box
# We use theme = None, so the charts have the same style as in the Dash dashboard
with col[0]:
    st.plotly_chart(make_price_chart(selected_company), use_container_width = True, theme = None)
    st.plotly_chart(make_sentiment_chart(selected_company), use_container_width = True, theme = None)
    # Here we add the About box with the information about the project
    with st.expander('About', expanded = True):
        st.write('''
            - **Project:** Integrated CA2 - MSc in Data Analytics - Feb 2026
            - **Author:** Mikel Rodrigo de Paula Pinto
            - **Student ID:** 2024044
            - **Scenario:** Forecasting the CLOSE price of 5 companies with Twitter sentiment and financial price data
            - **Companies:** Tesla (TSLA), Apple (AAPL), Boeing (BA), Disney (DIS) and Amazon (AMZN)
            - **Forecast:** 1, 3 and 5 days going forward
            - **Datasets:** stocktweet.csv (tweets of 2020) | Stock price data of 2020
            ''')

# Right column: the 2 tables of the company and the key results of all the tasks
with col[1]:
    st.subheader('Final forecasts (Task 7)')
    st.dataframe(make_forecast_table(selected_company), hide_index = True, use_container_width = True)
    st.subheader('RMSE of the 4 models in US dollars (Task 7)')
    st.dataframe(make_rmse_table(selected_company), hide_index = True, use_container_width = True)
    # Then we add the table with the key results of all the tasks
    st.subheader('Key results of all the tasks')
    # We use st.table, so the long key results are shown in more than one line
    st.table(pd.DataFrame(key_results).set_index('Task'))
