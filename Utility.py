import streamlit as st
import google.generativeai as genai
import os
import re
from dotenv import load_dotenv
from datetime import datetime
import pandas as pd
import numpy as np
from io import BytesIO
from faker import Faker
import uuid
import random
import string

# --- Constants ---
DIAGRAM_TYPES = [
    "Sequence Diagram",
    "Flowchart",
    "Class Diagram",
    "Entity-Relationship Diagram",
]
THEMES = ["Default (light)", "Dark"]
GEMINI_MODEL = "gemini-pro"

TEST_DATA_TYPES = [
    "String",
    "Integer",
    "Alphanumeric",
    "UUID",
    "Full Name",
    "Email",
    "Phone Number",
    "Address",
    "Date (YYYY-MM-DD)",
]


# --- Diagram Generator Functions ---

# This function remains in the sidebar of the first tab
def setup_api_key():
    """
    Loads the Google API key from .env or prompts the user for it.
    Returns the configured API key or None if not found/entered.
    """
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        st.warning("Google API key not found in .env file.")
        api_key = st.text_input("Please enter your Google API key:", type="password", key="api_key_input")

    if not api_key:
        st.error("❌ Google API key is required to proceed.")
        st.stop()

    try:
        genai.configure(api_key=api_key)
        return api_key
    except Exception as e:
        st.error(f"❌ Error configuring Google API: {e}")
        st.stop()

def generate_mermaid_code(diagram_type: str, input_text: str) -> str:
    """
    Generates Mermaid.js code using the Gemini API.

    Args:
        diagram_type: The type of diagram to generate.
        input_text: The user's code or description.

    Returns:
        The generated Mermaid code as a string.
    """
    model = genai.GenerativeModel(GEMINI_MODEL)
    prompt = (
        f"Analyze the following Python code or system description and generate a "
        f"Mermaid.js-compatible {diagram_type.lower()}.\n\n"
        f"Input:\n"
        f"```\n{input_text}\n```\n\n"
        f"Instructions: Only return a valid Mermaid diagram code block. "
        f"The code block should start with ```mermaid and end with ```. "
        f"Do not include any other text or explanations before or after the code block."
    )
    response = model.generate_content(prompt)
    return response.text.strip()

def extract_mermaid_code(raw_output: str) -> str | None:
    """
    Extracts the Mermaid code from the raw API response.

    Args:
        raw_output: The raw text response from the Gemini API.

    Returns:
        The extracted Mermaid code, or None if not found.
    """
    match = re.search(r"```mermaid\n(.*?)```", raw_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback for cases where the LLM might not use the ```mermaid wrapper
    if raw_output.strip().startswith(("graph", "sequenceDiagram", "classDiagram", "erDiagram")):
         return raw_output.strip()
    return None

def apply_dark_theme_styling():
    """Injects CSS to style the Mermaid diagram for a dark theme."""
    st.markdown(
        """
        <style>
            div.mermaid svg {
                background-color: #1e1e1e !important;
                color: white !important;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

def diagram_generator_ui():
    """Renders the UI for the Diagram Generator tab."""
    st.markdown("Generate technical diagrams using **Python code** or **natural language**!")

    # --- Sidebar for Configuration ---
    with st.sidebar:
        st.header("⚙️ Diagram Configuration")
        setup_api_key()
        diagram_type = st.selectbox("Select diagram type:", DIAGRAM_TYPES)
        theme = st.radio("Choose Mermaid diagram theme:", THEMES, horizontal=True)

    # --- Main Content Area for Input ---
    uploaded_file = st.file_uploader("📂 Upload a Python (.py) file (optional)", type=["py"], key="diagram_uploader")
    user_input = st.text_area("📝 Or describe your system/code here:", height=200, placeholder="e.g., A user logs into the system, requests data, and the system returns it.", key="diagram_input")

    final_input = ""
    if uploaded_file is not None:
        try:
            final_input = uploaded_file.read().decode("utf-8")
            st.success("✅ File uploaded and read successfully.")
        except Exception as e:
            st.error(f"Error reading file: {e}")
    elif user_input.strip():
        final_input = user_input.strip()

    if st.button("📈 Generate Diagram", type="primary"):
        if not final_input:
            st.warning("Please upload a Python file or enter a description.")
        else:
            with st.spinner("Generating diagram using Gemini..."):
                try:
                    raw_output = generate_mermaid_code(diagram_type, final_input)
                    mermaid_code = extract_mermaid_code(raw_output)

                    if mermaid_code:
                        if theme == "Dark":
                            apply_dark_theme_styling()

                        st.markdown("### 🖼️ Diagram Preview")
                        st.markdown(f"```mermaid\n{mermaid_code}\n```")

                        filename = f"{diagram_type.replace(' ', '_').lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mmd"
                        st.download_button(
                            label="💾 Download Mermaid Code",
                            data=mermaid_code,
                            file_name=filename,
                            mime="text/plain"
                        )
                    else:
                        st.error("❌ Could not extract a valid Mermaid diagram from the response. Please try again or refine your input.")
                        st.code(raw_output, language="text")

                except Exception as e:
                    st.error(f"❌ An error occurred while generating the diagram: {e}")


# --- Data Cleaning Functions ---

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Automatically performs a series of cleaning operations on a DataFrame
    and logs the steps to the Streamlit UI.
    """
    cleaned_df = df.copy()
    st.info(f"Original shape: {cleaned_df.shape}")

    # --- 1. Handle Columns with High Percentage of Missing Values ---
    st.markdown("##### 1. Handling Columns with High Missing Values")
    missing_threshold = 0.90
    high_missing_cols = [col for col in cleaned_df.columns if cleaned_df[col].isnull().sum() / len(cleaned_df) > missing_threshold]
    if high_missing_cols:
        cleaned_df.drop(columns=high_missing_cols, inplace=True)
        st.write(f"- Removed columns with more than {missing_threshold:.0%} missing values: **{', '.join(high_missing_cols)}**.")
    else:
        st.write("- No columns found with a high percentage of missing values.")
    st.write(f"Shape after removing high-missing columns: {cleaned_df.shape}")


    # --- 2. Data Type Correction ---
    st.markdown("##### 2. Correcting Data Types")
    corrected_cols = []
    for col in cleaned_df.columns:
        original_dtype = cleaned_df[col].dtype
        # Only attempt to convert object columns
        if original_dtype == 'object':
            # Attempt to convert to datetime
            df_converted_datetime = pd.to_datetime(cleaned_df[col], errors='coerce')
            # Heuristic: If more than 80% of non-NA values are valid datetimes, convert the column
            if cleaned_df[col].notna().sum() > 0 and df_converted_datetime.notna().sum() / cleaned_df[col].notna().sum() > 0.8:
                cleaned_df[col] = df_converted_datetime
                if cleaned_df[col].dtype != original_dtype:
                    corrected_cols.append(f"Converted column **{col}** from `{original_dtype}` to `datetime64[ns]`.")
                    continue # Skip to next column

            # Attempt to convert to numeric, ignoring errors
            df_converted_numeric = pd.to_numeric(cleaned_df[col], errors='coerce')

            # Heuristic: If more than 80% of non-NA values are numeric, convert the column
            if cleaned_df[col].notna().sum() > 0 and df_converted_numeric.notna().sum() / cleaned_df[col].notna().sum() > 0.8:
                # Use nullable integer type if no decimals are present
                if (df_converted_numeric.dropna() % 1 == 0).all():
                    cleaned_df[col] = df_converted_numeric.astype('Int64')
                else:
                    cleaned_df[col] = df_converted_numeric

                if cleaned_df[col].dtype != original_dtype:
                    corrected_cols.append(f"Converted column **{col}** from `{original_dtype}` to `{cleaned_df[col].dtype}`.")

    if corrected_cols:
        for step in corrected_cols:
            st.markdown(f"- {step}")
    else:
        st.write("- No columns required data type correction.")

    # --- 3. Clean String Columns ---
    st.markdown("##### 3. Cleaning Text Data")
    string_cols = cleaned_df.select_dtypes(include=['object']).columns
    if not string_cols.empty:
        # Strip whitespace
        stripped_cols = []
        for col in string_cols:
            if not cleaned_df[col].astype(str).str.strip().equals(cleaned_df[col]):
                cleaned_df[col] = cleaned_df[col].str.strip()
                stripped_cols.append(col)
        if stripped_cols:
            st.write(f"- Stripped leading/trailing whitespace from column(s): **{', '.join(stripped_cols)}**.")
        else:
            st.write("- No leading/trailing whitespace found to strip.")

        # Convert to lowercase
        lowercased_cols = []
        for col in string_cols:
            # Check if it's not already all lowercase to avoid unnecessary operations
            if not cleaned_df[col].str.islower().all():
                cleaned_df[col] = cleaned_df[col].str.lower()
                lowercased_cols.append(col)
        if lowercased_cols:
            st.write(f"- Converted text to lowercase for column(s): **{', '.join(lowercased_cols)}**.")
        else:
            st.write("- No text columns required lowercase conversion.")
    else:
        st.write("- No text columns found to clean.")

    # --- 4. Handle Missing Values ---
    st.markdown("##### 4. Handling Missing Values")
    missing_before = cleaned_df.isnull().sum()
    missing_cols = missing_before[missing_before > 0].index.tolist()

    if not missing_cols:
        st.write("- No missing values found.")
    else:
        for col in missing_cols:
            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                fill_value = cleaned_df[col].mean()
                cleaned_df[col].fillna(fill_value, inplace=True)
                st.write(f"- Filled {missing_before[col]} missing values in numeric column **{col}** with its mean (`{fill_value:.2f}`).")
            elif pd.api.types.is_datetime64_any_dtype(cleaned_df[col]):
                fill_value = cleaned_df[col].median() # Use median for dates to avoid extreme values
                cleaned_df[col].fillna(fill_value, inplace=True)
                st.write(f"- Filled {missing_before[col]} missing values in datetime column **{col}** with its median (`{fill_value.strftime('%Y-%m-%d')}`).")
            else: # Object/Categorical
                if not cleaned_df[col].mode().empty:
                    fill_value = cleaned_df[col].mode()[0]
                    cleaned_df[col].fillna(fill_value, inplace=True)
                    st.write(f"- Filled {missing_before[col]} missing values in categorical column **{col}** with its mode (`{fill_value}`).")

    # --- 5. Handle Outliers in Numeric Columns ---
    st.markdown("##### 5. Handling Outliers")
    numeric_cols = cleaned_df.select_dtypes(include=np.number).columns
    outlier_cols = []
    for col in numeric_cols:
        Q1 = cleaned_df[col].quantile(0.25)
        Q3 = cleaned_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = cleaned_df[(cleaned_df[col] < lower_bound) | (cleaned_df[col] > upper_bound)][col]
        if not outliers.empty:
            outlier_cols.append(f"Capped {len(outliers)} outliers in column **{col}**.")
            cleaned_df[col] = np.clip(cleaned_df[col], lower_bound, upper_bound)

    if outlier_cols:
        for step in outlier_cols:
            st.markdown(f"- {step}")
    else:
        st.write("- No significant outliers found in numeric columns.")


    # --- 6. Remove Duplicates ---
    st.markdown("##### 6. Removing Duplicates")
    original_rows = len(cleaned_df)
    cleaned_df.drop_duplicates(inplace=True)
    duplicates_removed = original_rows - len(cleaned_df)
    if duplicates_removed > 0:
        st.write(f"- Removed **{duplicates_removed}** duplicate row(s).")
    else:
        st.write("- No duplicate rows found.")

    cleaned_df.reset_index(drop=True, inplace=True)
    st.success(f"Final cleaned shape: {cleaned_df.shape}")
    return cleaned_df


def data_cleaning_ui():
    """Renders the UI for the Data Cleaning tab."""
    st.markdown("### Automated Data Cleaning")
    st.markdown("Upload your data file (CSV or Excel), and the tool will automatically perform common cleaning tasks like Handling Missing Values, Removing Duplicates, Data Type Conversion, Outlier Handling and Handling Special Cases.")

    uploaded_file = st.file_uploader(
        "📂 Upload a data file", type=["csv", "xlsx"], key="cleaner_uploader"
    )

    if uploaded_file:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            st.session_state.original_df = df
            # Clear previous cleaned data when a new file is uploaded
            if 'cleaned_df' in st.session_state:
                del st.session_state.cleaned_df
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")
            if 'original_df' in st.session_state:
                del st.session_state.original_df
            return

    if 'original_df' in st.session_state:
        st.subheader("Original Data Preview")
        st.dataframe(st.session_state.original_df.head(10))

        if st.button("🧼 Clean Data", type="primary", use_container_width=True):
            with st.spinner("Applying automated cleaning steps..."):
                try:
                    with st.expander("✨ Cleaning Process Log", expanded=True):
                        cleaned_df = clean_data(st.session_state.original_df)
                    st.session_state.cleaned_df = cleaned_df
                    st.success("✅ Data cleaning complete!")
                except Exception as e:
                    st.error(f"❌ An error occurred during cleaning: {e}")
                    if 'cleaned_df' in st.session_state:
                        del st.session_state.cleaned_df

    if 'cleaned_df' in st.session_state:
        st.subheader("✨ Cleaned Data Preview")
        df_to_show = st.session_state.cleaned_df
        st.dataframe(df_to_show)
        st.write(f"Shape after cleaning: {df_to_show.shape}")

        st.markdown("### 💾 Download Cleaned Data")
        output_format = st.radio(
            "Select output format:",
            ["CSV", "Excel"],
            horizontal=True,
            key="clean_output_format"
        )

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')

        if output_format == "CSV":
            data = df_to_show.to_csv(index=False).encode('utf-8')
            mime = "text/csv"
            filename = f"cleaned_data_{ts}.csv"
        elif output_format == "Excel":
            output = BytesIO()
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                df_to_show.to_excel(writer, index=False, sheet_name='cleaned_data')
            data = output.getvalue()
            mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            filename = f"cleaned_data_{ts}.xlsx"

        st.download_button(
            f"Download as {output_format}",
            data,
            file_name=filename,
            mime=mime,
            use_container_width=True
        )

# --- Test Data Generator Functions ---

def generate_test_data(schema_df: pd.DataFrame, num_rows: int) -> pd.DataFrame:
    """Generates a DataFrame with synthetic data based on a schema."""
    fake = Faker()
    data = {}
    for _, row in schema_df.iterrows():
        field_name = row["Field Name"]
        data_type = row["Data Type"]
        min_val = int(row["Min"]) if pd.notna(row["Min"]) else None
        max_val = int(row["Max"]) if pd.notna(row["Max"]) else None
        
        column_data = []
        for _ in range(num_rows):
            if data_type == "Integer":
                column_data.append(random.randint(min_val or 0, max_val or 99999))
            elif data_type == "String":
                column_data.append(fake.pystr(min_chars=min_val or 5, max_chars=max_val or 20))
            elif data_type == "Alphanumeric":
                chars = string.ascii_letters + string.digits
                length = random.randint(min_val or 8, max_val or 16)
                column_data.append(''.join(random.choice(chars) for i in range(length)))
            elif data_type == "UUID":
                column_data.append(str(uuid.uuid4()))
            elif data_type == "Full Name":
                column_data.append(fake.name())
            elif data_type == "Email":
                column_data.append(fake.email())
            elif data_type == "Phone Number":
                column_data.append(fake.phone_number())
            elif data_type == "Address":
                column_data.append(fake.address().replace("\n", ", "))
            elif data_type == "Date (YYYY-MM-DD)":
                column_data.append(fake.date())
            else:
                column_data.append(None)
        data[field_name] = column_data
    return pd.DataFrame(data)

def test_data_generator_ui():
    """Renders the UI for the Test Data Generator tab."""
    st.markdown("Define your data schema below and generate sample records.")

    if 'data_schema' not in st.session_state:
        st.session_state.data_schema = pd.DataFrame(
            [
                {"Field Name": "UserID", "Data Type": "UUID", "Min": None, "Max": None},
                {"Field Name": "FullName", "Data Type": "Full Name", "Min": None, "Max": None},
                {"Field Name": "EmailAddress", "Data Type": "Email", "Min": None, "Max": None},
                {"Field Name": "Age", "Data Type": "Integer", "Min": 18, "Max": 99},
            ]
        )

    with st.form(key="data_gen_form"):
        num_rows = st.number_input("Number of records to generate:", min_value=1, max_value=100, value=10)
        st.markdown("##### Data Schema")
        edited_df = st.data_editor(
            st.session_state.data_schema,
            num_rows="dynamic",
            column_config={
                "Field Name": st.column_config.TextColumn(required=True),
                "Data Type": st.column_config.SelectboxColumn("Data Type", options=TEST_DATA_TYPES, required=True),
                "Min": st.column_config.NumberColumn("Min Constraint", help="Min length for strings, min value for integers.", format="%d"),
                "Max": st.column_config.NumberColumn("Max Constraint", help="Max length for strings, max value for integers.", format="%d"),
            },
            use_container_width=True,
            key="data_editor"
        )
        submitted = st.form_submit_button("🧪 Generate Test Data", type="primary")

    if submitted:
        st.session_state.data_schema = edited_df
        if edited_df["Field Name"].isnull().any() or edited_df["Field Name"].eq("").any():
            st.error("❌ Field Name cannot be empty. Please provide a name for all fields.")
        else:
            with st.spinner("Generating data..."):
                try:
                    generated_df = generate_test_data(edited_df, num_rows)
                    st.session_state.generated_data = generated_df
                except Exception as e:
                    st.error(f"❌ An error occurred during data generation: {e}")
                    if 'generated_data' in st.session_state:
                        del st.session_state.generated_data

    if 'generated_data' in st.session_state:
        st.markdown("### 📄 Generated Data Preview")
        df_to_show = st.session_state.generated_data
        st.dataframe(df_to_show)

        st.markdown("### 💾 Download Data")
        output_format = st.radio("Select output format:", ["Text", "CSV", "JSON", "XML"], horizontal=True, key="output_format")

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        if output_format == "Text":
            data = df_to_show.to_string(index=False)
            mime = "text/plain"
            filename = f"data_{ts}.txt"
        elif output_format == "CSV":
            data = df_to_show.to_csv(index=False).encode('utf-8')
            mime = "text/csv"
            filename = f"data_{ts}.csv"
        elif output_format == "JSON":
            data = df_to_show.to_json(orient='records', indent=2).encode('utf-8')
            mime = "application/json"
            filename = f"data_{ts}.json"
        elif output_format == "XML":
            data = df_to_show.to_xml(index=False, root_name='records', row_name='record').encode('utf-8')
            mime = "application/xml"
            filename = f"data_{ts}.xml"

        st.download_button(f"Download as {output_format}", data, file_name=filename, mime=mime)


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(page_title="Code Assistant", page_icon="✨", layout="wide")
    st.title("✨ Code Assistant Suite")

    tab1, tab2, tab3 = st.tabs(["📊 Diagram Generator", "🧪 Test Data Generator", "🧹 Data Cleaning"])

    with tab1:
        diagram_generator_ui()

    with tab2:
        test_data_generator_ui()
    
    with tab3:
        data_cleaning_ui()

if __name__ == "__main__":
    main()