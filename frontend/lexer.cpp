#include "lexer.h"

#include <array>
#include <cctype>
#include <optional>
#include <sstream>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <iostream>

namespace {

/**
 * @brief Helper function to append a new token to the tokens list.
 * 
 * @param tokens The list of tokens being accumulated.
 * @param kind The type of token to push.
 * @param value The token's payload value.
 * @param line The token's line number.
 * @param column The token's column number.
 */
void push_token(
    std::vector<Token>& tokens,
    TokenType kind,
    TokenValue value,
    std::size_t line,
    std::size_t column
) {
    tokens.push_back(Token{kind, std::move(value), line, column});
}

/**
 * @brief Constructs a lexer error diagnostic.
 * 
 * @param message The detailed error message.
 * @param line The line where the error occurred.
 * @param column The column where the error occurred.
 * @return A constructed Diagnostic object for the lexer stage.
 */
Diagnostic lexer_error(std::string message, std::size_t line, std::size_t column) {
    return Diagnostic::error(DiagnosticCode::LexerError, std::move(message)).withSpan(line, column);
}

/**
 * @brief Checks if a character is valid as the start of an identifier (letters).
 */
bool is_identifier_start(char ch) {
    return std::isalpha(static_cast<unsigned char>(ch)) != 0;
}

/**
 * @brief Checks if a character is valid in the middle/end of an identifier (letters, digits, underscore).
 */
bool is_identifier_continue(char ch) {
    return std::isalnum(static_cast<unsigned char>(ch)) != 0 || ch == '_';
}

/**
 * @brief Checks if a character is a digit (0-9).
 */
bool is_digit(char ch) {
    return std::isdigit(static_cast<unsigned char>(ch)) != 0;
}

/**
 * @brief Converts a TokenValue variant into its string representation for display.
 */
std::string token_value_to_string(const TokenValue& value) {
    if (std::holds_alternative<std::monostate>(value)) {
        return {};
    }
    if (const auto* intValue = std::get_if<std::int64_t>(&value)) {
        return std::to_string(*intValue);
    }
    if (const auto* floatValue = std::get_if<double>(&value)) {
        std::ostringstream out;
        out << *floatValue;
        return out.str();
    }
    return std::get<std::string>(value);
}

/**
 * @brief Looks up a string to see if it matches a predefined language keyword.
 * 
 * @param text The string to look up.
 * @return An optional containing the mapped TokenType, or std::nullopt if it's not a keyword.
 */
std::optional<TokenType> lookup_keyword(std::string_view text) {
    static constexpr std::array<std::pair<std::string_view, TokenType>, 22> table = {{
        {"return", TokenType::Return},
        {"int", TokenType::Int},
        {"bool", TokenType::Bool},
        {"float", TokenType::Float},
        {"tensor", TokenType::Tensor},
        {"tuple", TokenType::Tuple},
        {"list", TokenType::List},
        {"true", TokenType::True},
        {"false", TokenType::False},
        {"layer", TokenType::Layer},
        {"fn", TokenType::Fn},
        {"config", TokenType::Config},
        {"struct", TokenType::Struct},
        {"enum", TokenType::Enum},
        {"if", TokenType::If},
        {"elif", TokenType::Elif},
        {"else", TokenType::Else},
        {"loop", TokenType::Loop},
        {"to", TokenType::To},
        {"break", TokenType::Break},
        {"str", TokenType::Str},
        {"callable", TokenType::Callable},
    }};
    for (const auto& [keyword, kind] : table) {
        if (keyword == text) {
            return kind;
        }
    };
    return std::nullopt;
}

} // namespace

const char* tokenTypeName(TokenType kind) {
    switch (kind) {
        case TokenType::Return:
            return "RETURN";
        case TokenType::Int:
            return "INT";
        case TokenType::Float:
            return "FLOAT";
        case TokenType::Str:
            return "STR";
        case TokenType::Bool:
            return "BOOL";
        case TokenType::Tensor:
            return "TENSOR";
        case TokenType::Callable:
            return "CALLABLE";
        case TokenType::Tuple:
            return "TUPLE";
        case TokenType::List:
            return "LIST";
        case TokenType::True:
            return "TRUE";
        case TokenType::False:
            return "FALSE";
        case TokenType::Layer:
            return "LAYER";
        case TokenType::Fn:
            return "FN";
        case TokenType::Config:
            return "CONFIG";
        case TokenType::Struct:
            return "STRUCT";
        case TokenType::Enum:
            return "ENUM";
        case TokenType::If:
            return "IF";
        case TokenType::Elif:
            return "ELIF";
        case TokenType::Else:
            return "ELSE";
        case TokenType::Loop:
            return "LOOP";
        case TokenType::To:
            return "TO";
        case TokenType::Break:
            return "BREAK";
        case TokenType::IntLit:
            return "INT_LIT";
        case TokenType::FloatLit:
            return "FLOAT_LIT";
        // case TokenType::BoolLit:
        //     return "BOOL_LIT";
        case TokenType::StringLit:
            return "STRING_LIT";
        case TokenType::Ident:
            return "IDENT";
        case TokenType::Plus:
            return "PLUS";
        case TokenType::Minus:
            return "MINUS";
        case TokenType::Star:
            return "STAR";
        case TokenType::Slash:
            return "SLASH";
        case TokenType::DoubleSlash:
            return "DOUBLE_SLASH";
        case TokenType::EqEq:
            return "EQ_EQ";
        case TokenType::Neq:
            return "NEQ";
        case TokenType::Lt:
            return "LT";
        case TokenType::Gt:
            return "GT";
        case TokenType::LtEq:
            return "LT_EQ";
        case TokenType::GtEq:
            return "GT_EQ";
        case TokenType::Amp:
            return "AMP";
        case TokenType::AmpAmp:
            return "AMP_AMP";
        case TokenType::PipePipe:
            return "PIPE_PIPE";
        case TokenType::Bang:
            return "BANG";
        case TokenType::Eq:
            return "EQUALS";
        case TokenType::Hash:
            return "HASH";
        case TokenType::Underscore:
            return "UNDERSCORE";
        case TokenType::OpenParen:
            return "OPEN_PAREN";
        case TokenType::CloseParen:
            return "CLOSE_PAREN";
        case TokenType::OpenBracket:
            return "OPEN_BRACKET";
        case TokenType::CloseBracket:
            return "CLOSE_BRACKET";
        case TokenType::Semi:
            return "SEMI";
        case TokenType::Colon:
            return "COLON";
        case TokenType::Comma:
            return "COMMA";
        case TokenType::Dot:
            return "DOT";
        case TokenType::DotDot:
            return "DOT_DOT";
        case TokenType::Pipe:
            return "PIPE";
        case TokenType::Arrow:
            return "ARROW";
        case TokenType::StarEq:
            return "STAR_EQ";
        case TokenType::Indent:
            return "INDENT";
        case TokenType::Dedent:
            return "DEDENT";
        case TokenType::Newline:
            return "NEWLINE";
        case TokenType::None:
            return "None";
        case TokenType::Eof:
            return "EOF";
    }
    return "EOF";
}

std::string tokenToString(const Token& token) {
    std::ostringstream out;
    out << tokenTypeName(token.kind);
    if (!std::holds_alternative<std::monostate>(token.value)) {
        out << '(' << token_value_to_string(token.value) << ')';
    }
    out << " (" << token.line << ':' << token.column << ')';
    return out.str();
}

TokenizeResult tokenizeWithDiagnostic(std::string_view source) {
    std::vector<Token> tokens;
    std::size_t line = 1;
    std::size_t column = 1;
    
    // Stack to keep track of indentation levels to emit INDENT/DEDENT tokens.
    // Starts with 0 for the base level.
    std::vector<std::size_t> indent_stack = {0};
    
    bool start_of_line = true;
    
    // Counter to ignore line breaks inside parentheses/brackets.
    std::size_t paren_level = 0;
    
    std::size_t index = 0;

    while (index < source.size()) {
        if (start_of_line) {
            std::size_t current_indent = 0;
            
            // Count leading whitespace to determine indentation level.
            // Spaces count as 1, tabs advance to the next 8-space boundary.
            while (index < source.size() && (source[index] == ' ' || source[index] == '\t')) {
                if (source[index] == ' ') {
                    current_indent += 1;
                } else {
                    current_indent = (current_indent / 8 + 1) * 8;
                }
                index += 1;
            }

            // If line is not entirely empty or just a comment
            if (index < source.size() && source[index] != '\n' && source[index] != '#') {
                const bool is_continuation =
                    source[index] == '-' && index + 1 < source.size() && source[index + 1] == '>';
                
                // Only process indentation if we're not inside unclosed parens
                // or if it's not a line continuation.
                if (paren_level == 0 && !is_continuation) {
                    if (current_indent > indent_stack.back()) {
                        indent_stack.push_back(current_indent);
                        push_token(
                            tokens,
                            TokenType::Indent,
                            std::monostate{},
                            line,
                            current_indent + 1
                        );

                    } else {
                        while (current_indent < indent_stack.back()) {
                            indent_stack.pop_back();
                            push_token(
                                tokens,
                                TokenType::Dedent,
                                std::monostate{},
                                line,
                                current_indent + 1
                            );
                        }
                        if (current_indent != indent_stack.back()) {
                            return lexer_error("Indentation error", line, current_indent + 1);
                        }
                    }
                }
            }

            column = current_indent + 1;
            start_of_line = false;
        }

        if (index >= source.size()) {
            break;
        }

        const char ch = source[index];
        const std::size_t start_column = column;

        // Identifiers and Keywords
        if (is_identifier_start(ch)) {
            const std::size_t start_index = index;
            while (index + 1 < source.size() && is_identifier_continue(source[index + 1])) {
                index += 1;
                column += 1;
            }
            const std::string_view text = source.substr(start_index, index - start_index + 1);

            if (const auto keyword = lookup_keyword(text)) {
                push_token(tokens, *keyword, std::monostate{}, line, start_column);
            } else if (text == "None") {
                push_token(tokens, TokenType::Ident, std::string("None"), line, start_column);
            } else {
                push_token(tokens, TokenType::Ident, std::string(text), line, start_column);
            }
            index += 1;
            column += 1;
            continue;
        }

        if (ch == '"') {
            std::string text;
            index += 1;
            column += 1;
            while (index < source.size() && source[index] != '"') {
                if (source[index] == '\n') {
                    return lexer_error("Unterminated string literal", line, column);
                }
                if (source[index] == '\\') {
                    if (index + 1 >= source.size() || source[index + 1] == '\n') {
                        return lexer_error("Unterminated escape sequence in string literal", line, column);
                    }
                    const char esc = source[index + 1];
                    switch (esc) {
                        case 'n': text.push_back('\n'); break;
                        case 't': text.push_back('\t'); break;
                        case 'r': text.push_back('\r'); break;
                        case '\\': text.push_back('\\'); break;
                        case '"': text.push_back('"'); break;
                        default: text.push_back(esc); break;
                    }
                    index += 2;
                    column += 2;
                    continue;
                }
                text.push_back(source[index]);
                index += 1;
                column += 1;
            }
            if (index >= source.size()) {
                return lexer_error("Unterminated string literal", line, column);
            }
            push_token(tokens, TokenType::StringLit, std::move(text), line, start_column);
            index += 1;
            column += 1;
            continue;
        }

        if (is_digit(ch)) {
            std::string text;
            text.push_back(ch);
            while (index + 1 < source.size() && is_digit(source[index + 1])) {
                index += 1;
                column += 1;
                text.push_back(source[index]);
            }

            bool is_float = false;
            if (index + 1 < source.size() && source[index + 1] == '.') {
                is_float = true;
                index += 1;
                column += 1;
                text.push_back(source[index]);
                while (index + 1 < source.size() && is_digit(source[index + 1])) {
                    index += 1;
                    column += 1;
                    text.push_back(source[index]);
                }
            }

            if (index + 1 < source.size() &&
                (source[index + 1] == 'e' || source[index + 1] == 'E')) {
                is_float = true;
                index += 1;
                column += 1;
                text.push_back(source[index]);
                if (index + 1 < source.size() &&
                    (source[index + 1] == '+' || source[index + 1] == '-')) {
                    index += 1;
                    column += 1;
                    text.push_back(source[index]);
                }
                while (index + 1 < source.size() && is_digit(source[index + 1])) {
                    index += 1;
                    column += 1;
                    text.push_back(source[index]);
                }
            }

            try {
                if (is_float) {
                    push_token(tokens, TokenType::FloatLit, std::stod(text), line, start_column);
                } else {
                    push_token(
                        tokens,
                        TokenType::IntLit,
                        static_cast<std::int64_t>(std::stoll(text)),
                        line,
                        start_column
                    );
                }
            } catch (const std::exception& error) {
                return lexer_error(
                    std::string("Invalid numeric literal '") + text + "': " + error.what(),
                    line,
                    start_column
                );
            }

            index += 1;
            column += 1;
            continue;
        }

        switch (ch) {
            case ';':
                push_token(tokens, TokenType::Semi, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case ':':
                push_token(tokens, TokenType::Colon, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case '.':
                if (index + 1 < source.size() && source[index + 1] == '.') {
                    push_token(tokens, TokenType::DotDot, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Dot, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '=':
                if (index + 1 < source.size() && source[index + 1] == '=') {
                    push_token(tokens, TokenType::EqEq, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Eq, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '!':
                if (index + 1 < source.size() && source[index + 1] == '=') {
                    push_token(tokens, TokenType::Neq, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Bang, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '&':
                if (index + 1 < source.size() && source[index + 1] == '&') {
                    push_token(tokens, TokenType::AmpAmp, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Amp, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '|':
                if (index + 1 < source.size() && source[index + 1] == '|') {
                    push_token(tokens, TokenType::PipePipe, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Pipe, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '<':
                if (index + 1 < source.size() && source[index + 1] == '=') {
                    push_token(tokens, TokenType::LtEq, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Lt, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '>':
                if (index + 1 < source.size() && source[index + 1] == '=') {
                    push_token(tokens, TokenType::GtEq, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Gt, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '+':
                push_token(tokens, TokenType::Plus, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case '-':
                if (index + 1 < source.size() && source[index + 1] == '>') {
                    push_token(tokens, TokenType::Arrow, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Minus, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '*':
                if (index + 1 < source.size() && source[index + 1] == '=') {
                    push_token(tokens, TokenType::StarEq, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Star, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '/':
                if (index + 1 < source.size() && source[index + 1] == '/') {
                    push_token(tokens, TokenType::DoubleSlash, std::monostate{}, line, column);
                    index += 2;
                    column += 2;
                } else {
                    push_token(tokens, TokenType::Slash, std::monostate{}, line, column);
                    index += 1;
                    column += 1;
                }
                break;
            case '#':
                while (index < source.size() && source[index] != '\n') {
                    index += 1;
                    column += 1;
                }
                break;
            case '(':
                paren_level += 1;
                push_token(tokens, TokenType::OpenParen, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case ')':
                if (paren_level > 0) {
                    paren_level -= 1;
                }
                push_token(tokens, TokenType::CloseParen, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case '[':
                paren_level += 1;
                push_token(tokens, TokenType::OpenBracket, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case ']':
                if (paren_level > 0) {
                    paren_level -= 1;
                }
                push_token(tokens, TokenType::CloseBracket, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case ',':
                push_token(tokens, TokenType::Comma, std::monostate{}, line, column);
                index += 1;
                column += 1;
                break;
            case '\n': {
                if (paren_level == 0) {
                    bool next_is_continuation = false;
                    std::size_t next = index + 1;
                    while (next < source.size() && (source[next] == ' ' || source[next] == '\t')) {
                        next += 1;
                    }
                    if (next + 1 < source.size() && source[next] == '-' && source[next + 1] == '>') {
                        next_is_continuation = true;
                    }
                    if (!next_is_continuation) {
                        push_token(tokens, TokenType::Newline, std::monostate{}, line, column);
                    }
                }
                line += 1;
                column = 1;
                start_of_line = true;
                index += 1;
                break;
            }
            case ' ':
            case '\t':
            case '\r':
                column += 1;
                index += 1;
                break;
            default:
                if (std::isspace(static_cast<unsigned char>(ch)) != 0) {
                    column += 1;
                    index += 1;
                    break;
                }
                return lexer_error(std::string("Unknown character '") + ch + "'", line, column);
        }
    }

    while (indent_stack.size() > 1) {
        indent_stack.pop_back();
        push_token(tokens, TokenType::Dedent, std::monostate{}, line, column);
    }
    push_token(tokens, TokenType::Eof, std::monostate{}, line, column);
    return tokens;
}

std::vector<Token> tokenize(std::string_view source) {
    TokenizeResult result = tokenizeWithDiagnostic(source);
    if (const auto* tokens = std::get_if<std::vector<Token>>(&result)) {
        return *tokens;
    }
    throw std::runtime_error(std::get<Diagnostic>(result).toString());
}
