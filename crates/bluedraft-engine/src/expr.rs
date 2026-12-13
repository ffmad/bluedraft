use anyhow::{anyhow, bail, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Evaluate a scalar math expression with variable substitution.
/// Supports `+`, `-`, `*`, `/`, `^`, unary `-`/`+`, parentheses, constants (`pi`, `tau`),
/// and functions (`min`, `max`, `abs`, `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan2`,
/// `clamp`, `floor`, `ceil`, `round`, `rad`, `deg`).
pub fn eval_expr(input: &str, vars: &BTreeMap<String, f64>) -> Result<f64> {
    let tokens = tokenize(input)?;
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        vars,
    };
    let val = parser.parse_add_sub()?;
    if parser.pos < parser.tokens.len() {
        bail!(
            "unexpected trailing token {:?} in expression {:?}",
            parser.tokens[parser.pos],
            input
        );
    }
    if !val.is_finite() {
        bail!(
            "expression {:?} evaluated to non-finite value {}",
            input,
            val
        );
    }
    Ok(val)
}

/// Extract all variable identifier names referenced by an expression (excluding built-in functions/constants).
pub fn extract_deps(input: &str) -> Result<BTreeSet<String>> {
    let tokens = tokenize(input)?;
    let mut deps = BTreeSet::new();
    for (i, tok) in tokens.iter().enumerate() {
        if let Token::Ident(name) = tok {
            let is_call = matches!(tokens.get(i + 1), Some(Token::LParen));
            if !is_call && !matches!(name.as_str(), "pi" | "PI" | "tau" | "TAU") {
                deps.insert(name.clone());
            }
        }
    }
    Ok(deps)
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize(input: &str) -> Result<Vec<Token>> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit()
            || (c == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit())
        {
            let start = i;
            let mut has_dot = c == '.';
            i += 1;
            while i < bytes.len() {
                let ch = bytes[i] as char;
                if ch.is_ascii_digit() {
                    i += 1;
                } else if ch == '.' && !has_dot {
                    has_dot = true;
                    i += 1;
                } else if (ch == 'e' || ch == 'E') && i + 1 < bytes.len() {
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i] as char, '+' | '-') {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            let num: f64 = input[start..i]
                .parse()
                .map_err(|_| anyhow!("invalid number {:?} in {:?}", &input[start..i], input))?;
            out.push(Token::Num(num));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                let ch = bytes[i] as char;
                if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
                    i += 1;
                } else {
                    break;
                }
            }
            out.push(Token::Ident(input[start..i].to_string()));
            continue;
        }
        match c {
            '+' => out.push(Token::Plus),
            '-' => out.push(Token::Minus),
            '*' => out.push(Token::Star),
            '/' => out.push(Token::Slash),
            '^' => out.push(Token::Caret),
            '(' => out.push(Token::LParen),
            ')' => out.push(Token::RParen),
            ',' => out.push(Token::Comma),
            _ => bail!("unexpected character {:?} in expression {:?}", c, input),
        }
        i += 1;
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    vars: &'a BTreeMap<String, f64>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn parse_add_sub(&mut self) -> Result<f64> {
        let mut v = self.parse_mul_div()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.pos += 1;
                    v += self.parse_mul_div()?;
                }
                Some(Token::Minus) => {
                    self.pos += 1;
                    v -= self.parse_mul_div()?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn parse_mul_div(&mut self) -> Result<f64> {
        let mut v = self.parse_power()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.pos += 1;
                    v *= self.parse_power()?;
                }
                Some(Token::Slash) => {
                    self.pos += 1;
                    let d = self.parse_power()?;
                    if d.abs() < 1e-15 {
                        bail!("division by zero in expression");
                    }
                    v /= d;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn parse_power(&mut self) -> Result<f64> {
        let base = self.parse_unary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            let exp = self.parse_power()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64> {
        match self.peek().cloned() {
            Some(Token::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_add_sub()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        bail!("missing closing ')' for function {name}");
                    }
                    self.pos += 1;
                    eval_fn(&name, &args)
                } else {
                    match name.as_str() {
                        "pi" | "PI" => Ok(std::f64::consts::PI),
                        "tau" | "TAU" => Ok(std::f64::consts::TAU),
                        _ => self
                            .vars
                            .get(&name)
                            .copied()
                            .ok_or_else(|| anyhow!("unknown variable {:?}", name)),
                    }
                }
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let v = self.parse_add_sub()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    bail!("missing closing ')'");
                }
                self.pos += 1;
                Ok(v)
            }
            other => bail!("unexpected token {:?}", other),
        }
    }
}

fn eval_fn(name: &str, args: &[f64]) -> Result<f64> {
    let check_n = |n: usize| -> Result<()> {
        if args.len() != n {
            bail!(
                "function {name} expects {n} argument(s), got {}",
                args.len()
            );
        }
        Ok(())
    };
    match name {
        "abs" => {
            check_n(1)?;
            Ok(args[0].abs())
        }
        "sqrt" => {
            check_n(1)?;
            Ok(args[0].sqrt())
        }
        "sin" => {
            check_n(1)?;
            Ok(args[0].sin())
        }
        "cos" => {
            check_n(1)?;
            Ok(args[0].cos())
        }
        "tan" => {
            check_n(1)?;
            Ok(args[0].tan())
        }
        "asin" => {
            check_n(1)?;
            Ok(args[0].asin())
        }
        "acos" => {
            check_n(1)?;
            Ok(args[0].acos())
        }
        "atan2" => {
            check_n(2)?;
            Ok(args[0].atan2(args[1]))
        }
        "min" => {
            if args.is_empty() {
                bail!("min requires at least 1 argument");
            }
            Ok(args.iter().copied().fold(f64::INFINITY, f64::min))
        }
        "max" => {
            if args.is_empty() {
                bail!("max requires at least 1 argument");
            }
            Ok(args.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        }
        "clamp" => {
            check_n(3)?;
            if !args[1].is_finite() || !args[2].is_finite() || args[1] > args[2] {
                bail!("clamp requires finite, ordered bounds");
            }
            Ok(args[0].clamp(args[1], args[2]))
        }
        "floor" => {
            check_n(1)?;
            Ok(args[0].floor())
        }
        "ceil" => {
            check_n(1)?;
            Ok(args[0].ceil())
        }
        "round" => {
            check_n(1)?;
            Ok(args[0].round())
        }
        "rad" => {
            check_n(1)?;
            Ok(args[0].to_radians())
        }
        "deg" => {
            check_n(1)?;
            Ok(args[0].to_degrees())
        }
        _ => bail!("unknown function {:?}", name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_expr_precedence_and_funcs() {
        let mut vars = BTreeMap::new();
        vars.insert("W".to_string(), 64.0);
        vars.insert("t".to_string(), 1.6);
        let v = eval_expr("W / 2 - t * 2 + max(1.0, 3.5)", &vars).unwrap();
        assert!((v - 32.3).abs() < 1e-9);
    }
}
