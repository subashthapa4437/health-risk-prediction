"""
MySQL Connection Module

Purpose:
This module manages the MySQL database connection.

It can:
- connect to MySQL Server
- create the project database if it does not exist
- test the database connection

Run:
    python -m src.database.mysql_connection
"""

import mysql.connector
from mysql.connector import Error

from src.config import (
    MYSQL_DATABASE,
    MYSQL_SERVER_CONFIG,
    MYSQL_DATABASE_CONFIG,
)


def get_server_connection():
    """
    Connect to MySQL Server without selecting a database.

    This is used when creating the database/schema for the first time.
    """

    return mysql.connector.connect(**MYSQL_SERVER_CONFIG)


def get_database_connection():
    """
    Connect directly to the project database.

    This is used after the database/schema already exists.
    """

    return mysql.connector.connect(**MYSQL_DATABASE_CONFIG)


def create_database_if_not_exists() -> None:
    """
    Create the project database/schema if it does not already exist.

    In MySQL Workbench, this will appear under the Schemas section.
    """

    try:
        connection = get_server_connection()
        cursor = connection.cursor()

        cursor.execute(
            f"""
            CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}`
            CHARACTER SET utf8mb4
            COLLATE utf8mb4_unicode_ci;
            """
        )

        connection.commit()

        print(f"Database/schema ready: {MYSQL_DATABASE}")

    except Error as error:
        print("Failed to create database/schema.")
        print(f"Error: {error}")

    finally:
        if "connection" in locals() and connection.is_connected():
            cursor.close()
            connection.close()


def test_mysql_connection() -> None:
    """
    Test connection to the project MySQL database.
    """

    try:
        connection = get_database_connection()

        if connection.is_connected():
            cursor = connection.cursor()

            cursor.execute("SELECT DATABASE();")
            selected_database = cursor.fetchone()[0]

            cursor.execute("SELECT VERSION();")
            mysql_version = cursor.fetchone()[0]

            print("MySQL connection successful.")
            print(f"Connected database/schema: {selected_database}")
            print(f"MySQL version: {mysql_version}")

    except Error as error:
        print("MySQL connection failed.")
        print(f"Error: {error}")

    finally:
        if "connection" in locals() and connection.is_connected():
            cursor.close()
            connection.close()
            print("MySQL connection closed.")


def main() -> None:
    """
    Main function for testing MySQL setup.
    """

    create_database_if_not_exists()
    test_mysql_connection()


if __name__ == "__main__":
    main()