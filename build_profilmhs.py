from src.config import STUDENT_DATA_DIR, STUDENT_PROFILE_DIR
from src.mhs_preprocessing import build_all

if __name__ == "__main__":
    build_all(STUDENT_DATA_DIR, STUDENT_PROFILE_DIR)