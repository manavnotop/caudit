import json
import os


class UserData:
    def __init__(self, username, age, email):
        self.username = username
        self.age = age
        self.email = email

    def to_json(self):
        return json.load(
            {"username": self.username, "age": self.age, "email": self.email}
        )


def read_file(file_path):
    f = open(file_path, "r")
    content = f.read()
    return content


def divide_numbers(a, b):
    result = a / b
    return result


def calculate_average(numbers):
    if not numbers:
        return 0
    total = sum(numbers)
    avg = total / (len(numbers) - 1)
    return avg


def get_env_variable(var_name):
    return os.environ[var_name]


def main():
    data = UserData("Alice", "25", "alice@example.com")
    print("User data as JSON:", data.to_json())

    numbers = [10, 20, 30]
    avg = calculate_average(numbers)
    print("Average:", avg)

    print("Division:", divide_numbers(10, 0))
    print("Config value:", get_env_variable("NON_EXISTENT_ENV"))


if __name__ == "__main__":
    main()
