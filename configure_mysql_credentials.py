import getpass
import os
import re
import sys
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import delete, inspect, select, update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"
REQUIRED_TABLES = {"products", "invoices", "invoice_items", "audit_logs"}
TEST_NAME = "StockPilot Phase 2 isolated verification"


def error_code(exc):
    current = exc
    for _ in range(4):
        original = getattr(current, "orig", current)
        args = getattr(original, "args", ())
        if args and isinstance(args[0], int):
            return args[0]
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
        if current is None:
            break
    return None


def hidden_prompt(prompt):
    if os.name == "nt":
        import msvcrt

        if not sys.stdin.isatty():
            raise RuntimeError("Run this helper from an interactive terminal.")
        sys.stdout.write(prompt)
        sys.stdout.flush()
        characters = []
        while True:
            character = msvcrt.getwch()
            if character in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(characters)
            if character == "\x03":
                raise KeyboardInterrupt
            if character == "\b":
                if characters:
                    characters.pop()
                continue
            if character in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue
            characters.append(character)
    return getpass.getpass(prompt)


def save_verified_url(url):
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines(keepends=True)
    matches = [
        index for index, line in enumerate(lines)
        if re.match(r"^\s*(?:export\s+)?DATABASE_URL\s*=", line)
    ]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one DATABASE_URL setting in .env.")

    index = matches[0]
    line = lines[index]
    body = line.rstrip("\r\n")
    newline = line[len(body):]
    prefix = body[:body.index("=") + 1]
    lines[index] = prefix + url.render_as_string(hide_password=False) + newline
    with ENV_PATH.open("w", encoding="utf-8", newline="") as env_file:
        env_file.writelines(lines)


def verify_credentials(base_url, username, password):
    candidate_url = base_url.set(username=username, password=password)
    candidate_engine = create_engine(
        candidate_url,
        connect_args={"connect_timeout": 5},
        pool_pre_ping=True,
    )
    try:
        with candidate_engine.connect() as connection:
            selected_database = connection.exec_driver_sql("SELECT DATABASE()").scalar_one_or_none()
        if selected_database != "stockpilot":
            print("mysql_connection=PASS")
            print("selected_database=FAIL")
            return None
        return candidate_url
    except Exception as exc:
        code = error_code(exc)
        print("mysql_connection=FAIL")
        if code == 1045:
            print("failure=authentication_rejected_for_configured_host")
            print("check=username_password_or_account_host_permissions")
        elif code == 1049:
            print("failure=database_stockpilot_not_found")
        elif code in {2002, 2003, 2006, 2013}:
            print("failure=mysql_host_unavailable_or_connection_lost")
        else:
            print("failure=connection_or_authentication_error")
            if code is not None:
                print("mysql_error_code=" + str(code))
        return None
    finally:
        candidate_engine.dispose()


def run_database_checks(database_url):
    os.environ["DATABASE_URL"] = database_url.render_as_string(hide_password=False)
    from backend.app.database import SessionLocal, engine, initialize_database
    from backend.app.models import Product

    if engine.dialect.name != "mysql" or engine.url.drivername != "mysql+pymysql":
        raise RuntimeError("Application engine is not configured for MySQL/PyMySQL.")
    if engine.url.database != "stockpilot":
        raise RuntimeError("Application engine is not targeting stockpilot.")

    initialize_database()
    tables = set(inspect(engine).get_table_names())
    if not REQUIRED_TABLES.issubset(tables):
        raise RuntimeError("One or more required application tables are missing.")

    test_sku = "PHASE2-VERIFY-" + os.urandom(16).hex().upper()
    product_id = None
    with SessionLocal.begin() as session:
        before = session.execute(
            select(Product.id, Product.sku, Product.name, Product.stock_quantity, Product.unit_price)
            .order_by(Product.id)
        ).tuples().all()
        if session.execute(select(Product.id).where(Product.sku == test_sku)).first():
            raise RuntimeError("Generated test SKU collision.")

        product = Product(sku=test_sku, name=TEST_NAME, stock_quantity=7, unit_price=1.25)
        session.add(product)
        session.flush()
        product_id = product.id

        inserted_quantity = session.execute(
            select(Product.stock_quantity).where(Product.id == product_id, Product.sku == test_sku)
        ).scalar_one()
        if inserted_quantity != 7:
            raise RuntimeError("Synthetic product retrieval failed.")

        session.execute(
            update(Product)
            .where(Product.id == product_id, Product.sku == test_sku, Product.name == TEST_NAME)
            .values(stock_quantity=23)
        )
        updated_quantity = session.execute(
            select(Product.stock_quantity).where(Product.id == product_id, Product.sku == test_sku)
        ).scalar_one()
        if updated_quantity != 23:
            raise RuntimeError("Synthetic product update verification failed.")

        deleted = session.execute(
            delete(Product).where(
                Product.id == product_id,
                Product.sku == test_sku,
                Product.name == TEST_NAME,
            )
        )
        if deleted.rowcount != 1:
            raise RuntimeError("Cleanup did not delete exactly the synthetic test product.")
        if session.execute(select(Product.id).where(Product.sku == test_sku)).first():
            raise RuntimeError("Synthetic product remains in the transaction.")

        after = session.execute(
            select(Product.id, Product.sku, Product.name, Product.stock_quantity, Product.unit_price)
            .order_by(Product.id)
        ).tuples().all()
        if before != after:
            raise RuntimeError("Existing product rows changed during the test.")

    with SessionLocal() as session:
        if session.execute(select(Product.id).where(Product.sku == test_sku)).first():
            raise RuntimeError("Synthetic product remains after commit.")
        committed_products = session.execute(
            select(Product.id, Product.sku, Product.name, Product.stock_quantity, Product.unit_price)
            .order_by(Product.id)
        ).tuples().all()
        if committed_products != before:
            raise RuntimeError("Existing product rows changed after cleanup.")

    print("authentication=PASS")
    print("selected_database=PASS (stockpilot)")
    print("required_tables=PASS (products,invoices,invoice_items,audit_logs)")
    print("insert_retrieve=PASS")
    print("stock_update=PASS (7 to 23)")
    print("synthetic_cleanup=PASS")
    print("existing_products_unchanged=PASS")


def main():
    if not ENV_PATH.is_file():
        print("configuration=FAIL (.env is missing)")
        return 1
    if not GITIGNORE_PATH.is_file() or ".env" not in {
        line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
    }:
        print("configuration=FAIL (.env is not explicitly ignored)")
        return 1

    raw_url = dotenv_values(ENV_PATH).get("DATABASE_URL")
    if not raw_url:
        print("configuration=FAIL (DATABASE_URL is missing)")
        return 1
    try:
        base_url = make_url(raw_url)
    except Exception:
        print("configuration=FAIL (DATABASE_URL is invalid)")
        return 1
    if base_url.drivername != "mysql+pymysql" or base_url.database != "stockpilot":
        print("configuration=FAIL (must target MySQL/PyMySQL database stockpilot)")
        return 1

    try:
        username = hidden_prompt("MySQL username (input hidden): ")
        password = hidden_prompt("MySQL password (input hidden): ")
    except (KeyboardInterrupt, EOFError):
        print("credential_check=CANCELLED")
        return 1
    except Exception:
        print("credential_check=FAIL (hidden terminal input unavailable)")
        return 1
    if not username or not password:
        print("credential_check=FAIL (username and password are required)")
        return 1

    verified_url = verify_credentials(base_url, username, password)
    username = None
    password = None
    if verified_url is None:
        print("configuration_saved=False")
        return 1

    try:
        save_verified_url(verified_url)
    except Exception as exc:
        print("credential_check=PASS")
        print("selected_database=PASS (stockpilot)")
        print("configuration_saved=FAIL")
        print("error_type=" + type(exc).__name__)
        return 1
    print("configuration_saved=True (.env; credentials not displayed)")

    try:
        run_database_checks(verified_url)
    except Exception as exc:
        code = error_code(exc)
        print("schema_or_crud=FAIL")
        print("error_type=" + type(exc).__name__)
        if code is not None:
            print("mysql_error_code=" + str(code))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
