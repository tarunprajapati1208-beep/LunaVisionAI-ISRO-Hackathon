from data.mock.mock_generator import MockDataGenerator

class LunarDataLoader:
    def __init__(self):
        self.generator = MockDataGenerator()

    def load_mock_data(self):
        return self.generator.generate_all()