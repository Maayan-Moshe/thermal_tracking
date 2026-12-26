First and foremost, the code should be written with clarity and readability in mind. This means using meaningful names, consistent formatting, and clear logic to make the code easy to understand and maintain. If any of the rules conflict with clarity and readability, prioritize clarity and readability.

## Naming

- Use descriptive and meaningful names for variables, functions, classes, and modules. Avoid using abbreviations or acronyms unless they are widely recognized and understood in the context of the project.
- lowercase_with_underscores for variable and function names (e.g., `calculate_density`).
- UpperCamelCase for class names (e.g., `ConicFeature`).
- UPPERCASE_WITH_UNDERSCORES for constants (e.g., `MAX_ITERATIONS`).
- get_ prefix for functions that return a value (e.g., `get_conic_weights`).
- set_ prefix for functions that modify a value (e.g., `set_conic_weights`).
- Use verbs for function names to indicate the action being performed (e.g., `calculate`, `transform`, `train`).
- Class named should be a job title like ('Calulator', 'Transformer', 'Trainer') representing the actions that the class performs.

## Code Structure
- Organize code into modules and packages based on functionality. For example, you might have a `network` module for the neural network architecture, a `training` module for training procedures, and a `utils` module for utility functions.
- No code duplication. Simple function or generic ones like math operations or file operations should be in a utils module. More complex functions that are specific to the project should be in the relevant module (e.g., network or training).
- all data operations should be performed under data_io folder.
- All activation, visualization, and tests should be organized under subfolders within their respective folders. Named appropriately to indicate their purpose (e.g., `activation_and_tests` for activation functions and tests, `visualization` for visualization tools).
- Each module should have a clear and single responsibility. For example, the `network` module should only contain code related to the neural network architecture, while the `training` module should only contain code related to training procedures.

## Code length
- Keep functions and methods concise. Ideally, a function should not exceed 6 lines of code. If a function is too long, consider breaking it down into smaller helper functions.
- Each class should ideally not exceed 100 lines of code. If a class is too long consider breaking it down into smaller classes or using helper functions to reduce the complexity of the class.
- Each module or file should ideally not exceed 250 lines of code. If a module is too long consider breaking it down into smaller modules based on functionality. For example, if the `network` module is too long, consider breaking it down into submodules such as `network.layers`, `network.utils`, etc.

## Code style
- Follow the PEP 8 style guide for Python code. This includes using 4 spaces for indentation, limiting lines to 79 characters, and using blank lines to separate functions and classes.
- Use docstrings to document functions, classes, and modules. Docstrings should describe the purpose of the function/class/module, its parameters, return values, and any exceptions that it may raise.
- All if statements which are configurable should be avoided and instead we should use parameters that are passed to the functions or classes. This allows for more flexibility and reusability of the code, as well as making it easier to test and debug. One way to avoid if statement is to use getattr with a string parameter see for example get_layers_list() network_torch\torch_utils.py. Another way is through inheritence and polymorphism, where we can have different classes for different cases and use a common interface to interact with them. This allows us to avoid if statements and instead rely on the behavior of the objects to determine the flow of the program. 
- All parameters should be saved in a JSON file and loaded from there. This allows for easy configuration and modification of parameters without having to change the code itself. It also allows for better organization and separation of concerns, as the parameters are stored separately from the code that uses them. Additionally, it makes it easier to share and reuse parameters across different parts of the project or even across different projects, as they can be easily loaded from a JSON file. Overall, using JSON files for parameters can lead to more flexible, maintainable, and reusable code.

## Documentation
- Ensure that all modules, classes, and functions are properly documented with clear and concise docstrings.
- Docstrings should follow the PEP 257 conventions and provide information about the purpose, parameters, return values, and exceptions of the documented entity.
- Keep documentation up-to-date with code changes to maintain accuracy and usefulness.

